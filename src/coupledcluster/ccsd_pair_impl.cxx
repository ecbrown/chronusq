/*
 *  This file is part of the Chronus Quantum (ChronusQ) software package
 *
 *  Copyright (C) 2014-2026 Li Research Group (University of Washington)
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License along
 *  with this program; if not, write to the Free Software Foundation, Inc.,
 *  51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 *  Contact the Developers:
 *    E-Mail: xsli@uw.edu
 *
 */
#include <chronusq_sys.hpp>
#ifdef CQ_HAS_TA

#include <coupledcluster/CCSDPair.hpp>
#include <util/mpi.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

namespace ChronusQ {
namespace ccpair {

  size_t denseBytesEstimate(size_t nActive, size_t nTotal, size_t elementBytes, bool eom, bool closedShell) {
    const long double na = static_cast<long double>(nActive), nt = static_cast<long double>(nTotal);
    // Gamma assembly (the blocks and the full tensor), the dressing (input and output of a mode product), the
    // accumulator of an EOM state, and the dense tensor of the gather (complex, over every orbital)
    long double bytes = (eom ? 6.0L : 4.0L) * na * na * na * na * static_cast<long double>(elementBytes);
    bytes += 16.0L * nt * nt * nt * nt;
    if (closedShell) bytes += 16.0L * (nt * 0.5L) * (nt * 0.5L) * (nt * 0.5L) * (nt * 0.5L);
    if (bytes > 1.0e18L) return std::numeric_limits<size_t>::max();
    return static_cast<size_t>(bytes);
  }

  namespace {

    template <typename T> using Arr = TA::TArray<T>;
    using Bound = std::vector<size_t>;

    /* CHRONUSQ_AIM_CC_PAIR_TIMING (any value but "0"): the wall time of each stage of the pair construction and the peak
     * resident memory of the process, one line per stage on stderr. The stages are separated by fences, so the numbers
     * are those of the stage. Off by default: a fence per stage is not free. */
    bool timingRequested() {
      static const bool on = [] {
        const char *e = std::getenv("CHRONUSQ_AIM_CC_PAIR_TIMING");
        return e && *e && std::string(e) != "0";
      }();
      return on;
    }

    double peakResidentGiB() {
      std::ifstream status("/proc/self/status");
      std::string line;
      while (std::getline(status, line))
        if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / (1024.0 * 1024.0);
      return -1.0;
    }

    struct StageTimer {
      std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
      bool on = timingRequested();
      void lap(const char *what, double gib = -1.0) {
        if (!on) return;
        TA::get_default_world().gop.fence();
        const auto now = std::chrono::steady_clock::now();
        std::cerr << "[CC pair] " << std::setw(34) << std::left << what << std::right << std::fixed << std::setprecision(3)
                  << std::setw(10) << std::chrono::duration<double>(now - last).count() << " s   peak resident "
                  << std::setprecision(2) << peakResidentGiB() << " GiB";
        if (gib >= 0.0) std::cerr << "   (block " << gib << " GiB)";
        std::cerr << std::endl;
        last = std::chrono::steady_clock::now();
      }
    };

    /* Occupied, virtual and the combined (occupied first) tiled ranges of the active spin orbitals. */
    struct Spaces {
      TA::TiledRange1 o, v, n;
      size_t no = 0, nv = 0, nblkO = 0, nblkV = 0;
    };

    Spaces makeSpaces(const TA::TiledRange1 &o, const TA::TiledRange1 &v) {
      Spaces s;
      s.o = o;
      s.v = v;
      s.no = o.extent();
      s.nv = v.extent();
      s.nblkO = o.tile_extent();
      s.nblkV = v.tile_extent();
      std::vector<size_t> marks;
      for (auto x : o.hashmarks()) marks.push_back(static_cast<size_t>(x));
      const auto vm = v.hashmarks();
      for (size_t k = 1; k < vm.size(); ++k) marks.push_back(s.no + static_cast<size_t>(vm[k]));
      s.n = TA::TiledRange1(marks.begin(), marks.end());
      return s;
    }

    template <typename T>
    Arr<T> zeros(const TA::TiledRange &tr) {
      Arr<T> a(TA::get_default_world(), tr);
      a.fill(T(0));
      return a;
    }

    /* In-place sum over the MPI ranks, in chunks that the integer count of the reduction can address. */
    template <typename T>
    void allReduceInPlace(T *data, size_t count) {
      const size_t chunk = size_t(1) << 27;
      for (size_t start = 0; start < count; start += chunk) {
        const size_t len = std::min(chunk, count - start);
        MPIAllReduce(data + start, static_cast<int>(len), data + start, MPI_COMM_WORLD);
      }
    }

    /* The whole array, row-major, on every rank. */
    template <typename T>
    std::vector<T> toDense(const Arr<T> &array) {
      Arr<T> a = array;  // a handle on the same tiles; the tiles are only read
      const auto &er = a.trange().elements_range();
      const size_t rank = er.rank();
      std::vector<size_t> stride(rank);
      size_t vol = 1;
      for (size_t d = rank; d-- > 0;) {
        stride[d] = vol;
        vol *= static_cast<size_t>(er.extent()[d]);
      }
      std::vector<T> dense(vol, T(0));
      TA::foreach_inplace(a, [&dense, &stride, rank](TA::Tensor<T> &tile) {
        const auto &lo = tile.range().lobound();
        const auto &up = tile.range().upbound();
        std::vector<size_t> idx(rank);
        for (size_t d = 0; d < rank; ++d) idx[d] = static_cast<size_t>(lo[d]);
        const size_t count = static_cast<size_t>(tile.range().volume());
        for (size_t k = 0; k < count; ++k) {
          size_t lin = 0;
          for (size_t d = 0; d < rank; ++d) lin += idx[d] * stride[d];
          dense[lin] += tile.data()[k];
          for (size_t d = rank; d-- > 0;) {
            if (++idx[d] < static_cast<size_t>(up[d])) break;
            idx[d] = static_cast<size_t>(lo[d]);
          }
        }
      });
      TA::get_default_world().gop.fence();
      allReduceInPlace(dense.data(), dense.size());
      return dense;
    }

    template <typename T>
    Arr<T> fromDense(const TA::TiledRange &tr, const std::vector<T> &dense) {
      Arr<T> a(TA::get_default_world(), tr);
      std::vector<size_t> ext;
      for (const auto &r : tr.data()) ext.push_back(static_cast<size_t>(r.extent()));
      a.init_elements([&dense, ext](const typename Arr<T>::index &i) {
        size_t lin = 0;
        for (size_t d = 0; d < ext.size(); ++d) lin = lin * ext[d] + static_cast<size_t>(i[d]);
        return dense[lin];
      });
      TA::get_default_world().gop.fence();
      return a;
    }

    /* tile bounds of a block given by one character per mode: o occupied, v virtual */
    void blockOf(const Spaces &sp, const char *cls, Bound &lower, Bound &upper) {
      const size_t rank = std::char_traits<char>::length(cls);
      lower.assign(rank, 0);
      upper.assign(rank, 0);
      for (size_t d = 0; d < rank; ++d) {
        if (cls[d] == 'o') { lower[d] = 0;        upper[d] = sp.nblkO; }
        else               { lower[d] = sp.nblkO; upper[d] = sp.nblkO + sp.nblkV; }
      }
    }

    /* full("p,q,r,s") block `cls` = sign * part(partIndex) */
    template <typename T>
    void putBlock4(Arr<T> &full, const Spaces &sp, const char *cls, const Arr<T> &part,
                   const char *partIndex, double sign) {
      Bound lo, up;
      blockOf(sp, cls, lo, up);
      full("p,q,r,s").block(lo, up) = sign * part(partIndex);
    }

    /* The dressing matrices X and Y of the T1 similarity transformation from the dense t1[a*no+i]. */
    template <typename T>
    void dressingMatrices(const Spaces &sp, const std::vector<T> &t1, Arr<T> &X, Arr<T> &Y) {
      const TA::TiledRange rNN{sp.n, sp.n};
      const size_t no = sp.no;
      X = Arr<T>(TA::get_default_world(), rNN);
      Y = Arr<T>(TA::get_default_world(), rNN);
      X.init_elements([&t1, no](const typename Arr<T>::index &I) {
        const size_t p = I[0], P = I[1];
        if (p == P) return T(1);
        if (p < no && P >= no) return T(-t1[(P - no) * no + p]);
        return T(0);
      });
      Y.init_elements([&t1, no](const typename Arr<T>::index &I) {
        const size_t r = I[0], R = I[1];
        if (r == R) return T(1);
        if (r >= no && R < no) return T(t1[(r - no) * no + R]);
        return T(0);
      });
      TA::get_default_world().gop.fence();
    }

    /* gamma and Gamma of the Lagrangian bra (l0, l1, l2) and the ket exp(T): the blocks of the T2-only operator, then
     * the exact T1 dressing. l1 and l2 may be absent (zero): the reference part of the bra alone, or a singles bra. */
    template <typename T>
    struct Lag {
      Arr<T> g;  // n x n:  <a_p^+ a_q>
      Arr<T> G;  // n^4:    <a_p^+ a_q^+ a_s a_r>
    };

    template <typename T>
    Lag<T> lagrangian(const Spaces &sp, const Arr<T> &t1, const Arr<T> &t2, T l0, const Arr<T> *l1p,
                      const Arr<T> *l2p) {
      auto &world = TA::get_default_world();
      const bool haveL1 = l1p != nullptr, haveL2 = l2p != nullptr;
      StageTimer timer;
      const TA::TiledRange rOO{sp.o, sp.o}, rNN{sp.n, sp.n}, rNNNN{sp.n, sp.n, sp.n, sp.n};
      Arr<T> Id(world, rOO);
      Id.init_elements([](const typename Arr<T>::index &i) { return i[0] == i[1] ? T(1) : T(0); });
      world.gop.fence();

      // intermediates of L and T2 (lambda-tilde times t2 contractions)
      Arr<T> X1, Y2, A, W, K;
      if (haveL2) {
        const Arr<T> &l2 = *l2p;
        X1("B,D") = l2("b,c,D,d") * t2("b,c,B,d");          // sum l2[b,c,D,d] t2[b,c,B,d]       (oo)
        Y2("f,a") = l2("e,f,m,n") * t2("e,a,m,n");          // sum l2[e,f,m,n] t2[e,a,m,n]       (vv)
        W("A,B,C,D") = t2("c,d,A,B") * l2("c,d,C,D");       // sum l2[c,d,C,D] t2[c,d,A,B]       (oooo)
        K("f,n,a,i") = l2("e,f,m,n") * t2("e,a,m,i");       // sum l2[e,f,m,n] t2[e,a,m,i]       (vovo)
      }
      if (haveL1) {
        const Arr<T> &l1 = *l1p;
        A("a,j") = l1("e,m") * t2("e,a,m,j");               // sum l1[e,m] t2[e,a,m,j]           (vo)
      }

      timer.lap("intermediates of L and T2");

      // ---- one-body density of the T2-only operator
      Arr<T> gf = zeros<T>(rNN);
      {
        Bound lo, up;
        blockOf(sp, "oo", lo, up);
        gf("p,q").block(lo, up) = l0 * Id("p,q");
        if (haveL2) gf("p,q").block(lo, up) -= 0.5 * X1("p,q");
        if (haveL1) {
          blockOf(sp, "ov", lo, up);
          gf("p,q").block(lo, up) = A("q,p");
          blockOf(sp, "vo", lo, up);
          gf("p,q").block(lo, up) = (*l1p)("p,q");
        }
        if (haveL2) {
          blockOf(sp, "vv", lo, up);
          gf("p,q").block(lo, up) = 0.5 * Y2("p,q");
        }
      }

      // ---- two-body density of the T2-only operator, class by class (physicist order p,q,r,s = <p+ q+ s r>)
      Arr<T> Gf = zeros<T>(rNNNN);
      timer.lap("one-body density, allocation of n^4");
      {
        // oooo: l0 (d_pr d_qs - d_ps d_qr), the connected 1/2 W and the one-body terms 1/2 d X1
        Arr<T> c;
        c("A,B,C,D") = l0 * Id("A,C") * Id("B,D");
        c("A,B,C,D") -= l0 * Id("A,D") * Id("B,C");
        if (haveL2) {
          c("A,B,C,D") += 0.5 * W("A,B,C,D");
          c("A,B,C,D") -= 0.5 * Id("A,C") * X1("B,D");
          c("A,B,C,D") += 0.5 * Id("A,D") * X1("B,C");
          c("A,B,C,D") += 0.5 * Id("B,C") * X1("A,D");
          c("A,B,C,D") -= 0.5 * Id("B,D") * X1("A,C");
        }
        putBlock4(Gf, sp, "oooo", c, "p,q,r,s", 1.0);
      }
      timer.lap("oooo block");
      {
        // oovv: l0 t2 and, for the lambda terms, the three-amplitude contractions
        Arr<T> c;
        c("i,j,a,b") = l0 * t2("a,b,i,j");
        if (haveL2) {
          Arr<T> U;
          U("i,j,a,b") = X1("i,n") * t2("a,b,n,j");
          c("i,j,a,b") -= 0.5 * U("i,j,a,b");
          c("i,j,a,b") += 0.5 * U("j,i,a,b");
          c("i,j,a,b") += 0.25 * (W("i,j,m,n") * t2("a,b,m,n"));
          Arr<T> S;
          S("a,b,i,j") = Y2("f,a") * t2("f,b,i,j");
          c("i,j,a,b") -= 0.5 * S("a,b,i,j");
          c("i,j,a,b") += 0.5 * S("b,a,i,j");
          Arr<T> M;
          M("i,j,a,b") = K("f,n,a,i") * t2("f,b,n,j");
          c("i,j,a,b") += M("i,j,a,b");
          c("i,j,a,b") -= M("j,i,a,b");
        }
        putBlock4(Gf, sp, "oovv", c, "p,q,r,s", 1.0);
      }
      timer.lap("oovv block");
      if (haveL2) {
        const Arr<T> &l2 = *l2p;
        putBlock4(Gf, sp, "vvoo", l2, "p,q,r,s", 1.0);
        timer.lap("vvoo block");
        {
          // nV^4 elements: the one block that decides the memory of the whole density
          Arr<T> c;
          c("a,b,c,d") = 0.5 * (l2("a,b,m,n") * t2("c,d,m,n"));
          putBlock4(Gf, sp, "vvvv", c, "p,q,r,s", 1.0);
        }
        timer.lap("vvvv block (contraction + copy)",
                  static_cast<double>(sp.nv) * sp.nv * sp.nv * sp.nv * sizeof(T) / (1024.0 * 1024.0 * 1024.0));
        {
          // ovov and its antisymmetry partners ovvo, voov, vovo
          Arr<T> c;
          c("A,B,C,D") = -1.0 * K("B,C,D,A");
          c("A,B,C,D") += 0.5 * Id("A,C") * Y2("B,D");
          putBlock4(Gf, sp, "ovov", c, "p,q,r,s", 1.0);
          putBlock4(Gf, sp, "ovvo", c, "p,q,s,r", -1.0);
          putBlock4(Gf, sp, "voov", c, "q,p,r,s", -1.0);
          putBlock4(Gf, sp, "vovo", c, "q,p,s,r", 1.0);
        }
      }
      if (haveL1) {
        const Arr<T> &l1 = *l1p;
        {
          // ovoo and vooo
          Arr<T> c;
          c("i,a,j,k") = Id("i,j") * l1("a,k");
          c("i,a,j,k") -= Id("i,k") * l1("a,j");
          putBlock4(Gf, sp, "ovoo", c, "p,q,r,s", 1.0);
          putBlock4(Gf, sp, "vooo", c, "q,p,r,s", -1.0);
        }
        {
          // ooov and oovo
          Arr<T> c;
          c("i,j,k,a") = -1.0 * (l1("e,k") * t2("e,a,i,j"));
          c("i,j,k,a") += Id("i,k") * A("a,j");
          c("i,j,k,a") -= Id("j,k") * A("a,i");
          putBlock4(Gf, sp, "ooov", c, "p,q,r,s", 1.0);
          putBlock4(Gf, sp, "oovo", c, "p,q,s,r", -1.0);
        }
        {
          // ovvv and vovv
          Arr<T> c;
          c("i,a,b,c") = -1.0 * (l1("a,m") * t2("b,c,m,i"));
          putBlock4(Gf, sp, "ovvv", c, "p,q,r,s", 1.0);
          putBlock4(Gf, sp, "vovv", c, "q,p,r,s", -1.0);
        }
      }
      world.gop.fence();
      timer.lap("ovov, ovoo, ooov, ovvv blocks");

      // ---- the exact T1 dressing: Gamma = X x X x Y x Y G,  gamma = X g Y^T
      std::vector<T> t1d = toDense(t1);
      Arr<T> X, Y;
      dressingMatrices(sp, t1d, X, Y);
      Lag<T> out;
      {
        Arr<T> tmp;
        tmp("P,q") = gf("P,Q") * Y("q,Q");
        out.g("p,q") = X("p,P") * tmp("P,q");
      }
      {
        Arr<T> D1;
        D1("p,Q,R,S") = X("p,P") * Gf("P,Q,R,S");
        Gf = Arr<T>();
        Arr<T> D2;
        D2("p,q,R,S") = X("q,Q") * D1("p,Q,R,S");
        D1 = Arr<T>();
        Arr<T> D3;
        D3("p,q,r,S") = Y("r,R") * D2("p,q,R,S");
        D2 = Arr<T>();
        out.G("p,q,r,s") = Y("s,S") * D3("p,q,r,S");
      }
      world.gop.fence();
      timer.lap("T1 dressing (four mode products)");
      return out;
    }

    /* gathered dense densities */
    struct Dense {
      size_t n = 0;                       // all orbitals
      std::vector<dcomplex> gamma;        // [n*n]
      std::vector<dcomplex> pair;         // [n^4], chemist order
    };

    /* The active-space block of the dense tensors, at the offset of the frozen core. */
    template <typename T>
    void gatherLag(Lag<T> &lag, size_t nTotal, size_t offset, Dense &dense) {
      dense.n = nTotal;
      dense.gamma.assign(nTotal * nTotal, dcomplex(0.0, 0.0));
      dense.pair.assign(nTotal * nTotal * nTotal * nTotal, dcomplex(0.0, 0.0));
      TA::foreach_inplace(lag.g, [&dense, nTotal, offset](TA::Tensor<T> &tile) {
        const auto &lo = tile.range().lobound();
        const auto &up = tile.range().upbound();
        size_t k = 0;
        for (size_t p = lo[0]; p < static_cast<size_t>(up[0]); ++p)
          for (size_t q = lo[1]; q < static_cast<size_t>(up[1]); ++q, ++k)
            dense.gamma[(offset + p) * nTotal + (offset + q)] += dcomplex(tile.data()[k]);
      });
      TA::foreach_inplace(lag.G, [&dense, nTotal, offset](TA::Tensor<T> &tile) {
        const auto &lo = tile.range().lobound();
        const auto &up = tile.range().upbound();
        size_t k = 0;
        for (size_t p = lo[0]; p < static_cast<size_t>(up[0]); ++p)
          for (size_t q = lo[1]; q < static_cast<size_t>(up[1]); ++q)
            for (size_t r = lo[2]; r < static_cast<size_t>(up[2]); ++r)
              for (size_t s = lo[3]; s < static_cast<size_t>(up[3]); ++s, ++k) {
                // physicist <p+ q+ s r> -> chemist [P,Q,R,S] = <P+ R+ S Q>:  P = p, R = q, S = s, Q = r
                const size_t P = offset + p, Q = offset + r, R = offset + q, S = offset + s;
                dense.pair[((P * nTotal + Q) * nTotal + R) * nTotal + S] += dcomplex(tile.data()[k]);
              }
      });
      TA::get_default_world().gop.fence();
      allReduceInPlace(dense.gamma.data(), dense.gamma.size());
      allReduceInPlace(dense.pair.data(), dense.pair.size());
    }

    /* Frozen orbitals: the core is an uncorrelated determinant factor (every element with a core index is the product
     * of one-particle densities), a frozen virtual orbital holds nothing. */
    void embedFrozen(Dense &d, size_t nFzc, size_t nAct) {
      const size_t n = d.n;
      for (size_t c = 0; c < nFzc; ++c) d.gamma[c * n + c] = dcomplex(1.0, 0.0);
      if (nFzc == 0) return;
      const auto &g = d.gamma;
      for (size_t p = 0; p < n; ++p)
        for (size_t q = 0; q < n; ++q)
          for (size_t r = 0; r < n; ++r)
            for (size_t s = 0; s < n; ++s) {
              if (p >= nFzc && q >= nFzc && r >= nFzc && s >= nFzc) continue;
              d.pair[((p * n + q) * n + r) * n + s] = g[p * n + q] * g[r * n + s] - g[p * n + s] * g[r * n + q];
            }
      (void)nAct;
    }

    /* max |sum_r pair[p,q,r,r] - (N-1) gamma[p,q]| */
    double partialTraceDeviation(const Dense &d, double nElectrons) {
      const size_t n = d.n;
      double worst = 0.0;
      for (size_t p = 0; p < n; ++p)
        for (size_t q = 0; q < n; ++q) {
          dcomplex s(0.0, 0.0);
          for (size_t r = 0; r < n; ++r) s += d.pair[((p * n + q) * n + r) * n + r];
          worst = std::max(worst, std::abs(s - (nElectrons - 1.0) * d.gamma[p * n + q]));
        }
      return worst;
    }

    aim::CoupledClusterPairExport refusal(const std::string &why) {
      aim::CoupledClusterPairExport e;
      e.unavailableReason = why;
      return e;
    }

    std::string tooLarge(size_t nActive, size_t nTotal, size_t need, size_t budget, bool eom) {
      std::ostringstream os;
      os << std::fixed << std::setprecision(2);
      os << "cc_pair_density_too_large: the dense pair density of " << nTotal << " orbitals (" << nActive
         << " active) holds n^4 = " << static_cast<double>(nTotal) * nTotal * nTotal * nTotal
         << " elements and needs about " << static_cast<double>(need) / 1073741824.0 << " GiB per rank at its peak"
         << (eom ? " (EOM state: six dressed densities are combined)" : "") << ", over the budget of "
         << static_cast<double>(budget) / 1073741824.0
         << " GiB (CHRONUSQ_AIM_CC_PAIR_MEMORY_GB); the vvvv block alone takes nV^4 elements";
      return os.str();
    }

    /* The spin-orbital amplitudes of the T2-only construction -> dense gather, frozen embedding, self check. */
    template <typename T>
    aim::CoupledClusterPairExport finish(Lag<T> &lag, const Spaces &sp, size_t nFzc, size_t nFzv) {
      const size_t nAct = sp.no + sp.nv, nTotal = nFzc + nAct + nFzv;
      StageTimer timer;
      Dense dense;
      gatherLag(lag, nTotal, nFzc, dense);
      lag.g = Arr<T>();
      lag.G = Arr<T>();
      timer.lap("gather to the dense chemist tensor");
      embedFrozen(dense, nFzc, nAct);
      timer.lap("frozen-orbital embedding");
      aim::CoupledClusterPairExport out;
      out.restricted = false;
      out.n = nTotal;
      out.nFrozenCore = nFzc;
      out.nFrozenVirtual = nFzv;
      const double nElectrons = static_cast<double>(nFzc + sp.no);
      out.selfCheckPartialTrace = partialTraceDeviation(dense, nElectrons);
      out.gamma = std::move(dense.gamma);
      out.pair = std::move(dense.pair);
      return out;
    }

    template <typename T>
    Spaces spacesOf(const Arr<T> &t2) {
      return makeSpaces(t2.trange().data()[2], t2.trange().data()[0]);
    }

    /* ---- spin expansion of closed-shell amplitudes: spin orbitals ordered alpha block, beta block in each space */
    template <typename T>
    std::vector<T> expandOne(const std::vector<T> &x, size_t no, size_t nv) {
      // x[a*no+i] spatial -> [A*NO+I] with spin conservation
      const size_t NO = 2 * no, NV = 2 * nv;
      std::vector<T> y(NV * NO, T(0));
      for (size_t s = 0; s < 2; ++s)
        for (size_t a = 0; a < nv; ++a)
          for (size_t i = 0; i < no; ++i) y[(s * nv + a) * NO + (s * no + i)] = x[a * no + i];
      return y;
    }

    template <typename T>
    std::vector<T> expandTwo(const std::vector<T> &x, size_t no, size_t nv) {
      // alpha-beta amplitude x[a,b,i,j] -> antisymmetrised spin-orbital tensor
      const size_t NO = 2 * no, NV = 2 * nv;
      std::vector<T> y(NV * NV * NO * NO, T(0));
      auto X = [&](size_t a, size_t b, size_t i, size_t j) { return x[((a * nv + b) * no + i) * no + j]; };
      for (size_t A = 0; A < NV; ++A)
        for (size_t B = 0; B < NV; ++B)
          for (size_t I = 0; I < NO; ++I)
            for (size_t J = 0; J < NO; ++J) {
              const size_t sA = A / nv, sB = B / nv, sI = I / no, sJ = J / no;
              const size_t a = A % nv, b = B % nv, i = I % no, j = J % no;
              T value(0);
              if (sA == sI && sB == sJ) value += X(a, b, i, j);
              if (sA == sJ && sB == sI) value -= X(a, b, j, i);
              y[((A * NV + B) * NO + I) * NO + J] = value;
            }
      return y;
    }

    /* index of spatial orbital P (of the space layout fzc, occ, vir, fzv) with spin s in the spin-orbital order that
     * keeps each space together with the alpha block first */
    struct SpinMap {
      size_t nFzc, no, nv, nFzv;
      size_t operator()(size_t s, size_t P) const {
        if (P < nFzc) return s * nFzc + P;
        P -= nFzc;
        if (P < no) return 2 * nFzc + s * no + P;
        P -= no;
        if (P < nv) return 2 * (nFzc + no) + s * nv + P;
        P -= nv;
        return 2 * (nFzc + no + nv) + s * nFzv + P;
      }
    };

    /* spin sum of the spin-orbital densities of the full space (spin-orbital order of SpinMap) to spatial orbitals */
    aim::CoupledClusterPairExport spinSum(aim::CoupledClusterPairExport &so, size_t nFzc, size_t no, size_t nv,
                                          size_t nFzv) {
      const size_t nSp = nFzc + no + nv + nFzv, nSo = so.n;
      SpinMap map{nFzc, no, nv, nFzv};
      aim::CoupledClusterPairExport out;
      out.restricted = true;
      out.n = nSp;
      out.nFrozenCore = nFzc;
      out.nFrozenVirtual = nFzv;
      out.selfCheckPartialTrace = so.selfCheckPartialTrace;
      out.gamma.assign(nSp * nSp, dcomplex(0.0, 0.0));
      out.pair.assign(nSp * nSp * nSp * nSp, dcomplex(0.0, 0.0));
      for (size_t s = 0; s < 2; ++s)
        for (size_t P = 0; P < nSp; ++P)
          for (size_t Q = 0; Q < nSp; ++Q) out.gamma[P * nSp + Q] += so.gamma[map(s, P) * nSo + map(s, Q)];
      for (size_t P = 0; P < nSp; ++P)
        for (size_t Q = 0; Q < nSp; ++Q)
          for (size_t R = 0; R < nSp; ++R)
            for (size_t S = 0; S < nSp; ++S) {
              dcomplex sum(0.0, 0.0);
              for (size_t s = 0; s < 2; ++s) {
                const size_t p = map(s, P), q = map(s, Q);
                for (size_t t = 0; t < 2; ++t) {
                  const size_t r = map(t, R), u = map(t, S);
                  sum += so.pair[((p * nSo + q) * nSo + r) * nSo + u];
                }
              }
              out.pair[((P * nSp + Q) * nSp + R) * nSp + S] = sum;
            }
      so.gamma.clear(); so.gamma.shrink_to_fit();
      so.pair.clear(); so.pair.shrink_to_fit();
      return out;
    }

    TA::TiledRange1 spinRange(const TA::TiledRange1 &spatial, size_t count) {
      size_t block = 1;
      for (size_t k = 0; k < spatial.tile_extent(); ++k)
        block = std::max<size_t>(block, spatial.tile(k).second - spatial.tile(k).first);
      std::vector<size_t> marks{0};
      for (size_t x = block; x < count; x += block) marks.push_back(x);
      marks.push_back(count);
      return TA::TiledRange1(marks.begin(), marks.end());
    }

    template <typename T>
    Arr<T> expandedOne(const Arr<T> &x, const Spaces &spSo, size_t no, size_t nv) {
      const auto dense = expandOne(toDense(x), no, nv);
      return fromDense(TA::TiledRange{spSo.v, spSo.o}, dense);
    }

    template <typename T>
    Arr<T> expandedTwo(const Arr<T> &x, const Spaces &spSo, size_t no, size_t nv) {
      const auto dense = expandTwo(toDense(x), no, nv);
      return fromDense(TA::TiledRange{spSo.v, spSo.v, spSo.o, spSo.o}, dense);
    }

  } // namespace

  /* ------------------------------------------------------------------------------------------------------ */

  template <typename MatsT>
  aim::CoupledClusterPairExport lambdaGroundState(
      const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, const TA::TArray<MatsT> &l1,
      const TA::TArray<MatsT> &l2, size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes) {
    const Spaces sp = spacesOf(t2);
    const size_t nAct = sp.no + sp.nv, nTotal = nFrozenCore + nAct + nFrozenVirtual;
    const size_t need = denseBytesEstimate(nAct, nTotal, sizeof(MatsT), false, false);
    if (need > budgetBytes) return refusal(tooLarge(nAct, nTotal, need, budgetBytes, false));
    Lag<MatsT> lag = lagrangian<MatsT>(sp, t1, t2, MatsT(1), &l1, &l2);
    aim::CoupledClusterPairExport out = finish(lag, sp, nFrozenCore, nFrozenVirtual);
    out.denseBytes = need;
    return out;
  }

  template <typename MatsT>
  aim::CoupledClusterPairExport eomState(
      const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, MatsT r0, const TA::TArray<MatsT> &r1,
      const TA::TArray<MatsT> &r2, MatsT l0, const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
      size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes) {
    const Spaces sp = spacesOf(t2);
    const size_t nAct = sp.no + sp.nv, nTotal = nFrozenCore + nAct + nFrozenVirtual;
    const size_t need = denseBytesEstimate(nAct, nTotal, sizeof(MatsT), true, false);
    if (need > budgetBytes) return refusal(tooLarge(nAct, nTotal, need, budgetBytes, true));

    // Gamma_EOM = r0 F(0) + dF/de + <L|R'> Gamma_1 + Gamma_S[L2.R1]; F(e) = Lagrangian density of (T + e R'; l0, L1, L2),
    // a polynomial of degree four in e, so that the four-point stencil is the exact derivative
    const double h = 0.5;
    auto shifted = [&](double eps, Arr<MatsT> &s1, Arr<MatsT> &s2) {
      s1("a,i") = t1("a,i") + eps * r1("a,i");
      s2("a,b,i,j") = t2("a,b,i,j") + eps * r2("a,b,i,j");
    };
    Lag<MatsT> acc;
    auto accumulate = [&](Lag<MatsT> &x, MatsT c, bool first) {
      if (first) {
        acc.g("p,q") = c * x.g("p,q");
        acc.G("p,q,r,s") = c * x.G("p,q,r,s");
      } else {
        acc.g("p,q") += c * x.g("p,q");
        acc.G("p,q,r,s") += c * x.G("p,q,r,s");
      }
      x.g = Arr<MatsT>();
      x.G = Arr<MatsT>();
    };
    {
      Lag<MatsT> f0 = lagrangian<MatsT>(sp, t1, t2, l0, &l1, &l2);
      accumulate(f0, r0, true);
    }
    const double weight[4] = {8.0 / (12.0 * h), -8.0 / (12.0 * h), -1.0 / (12.0 * h), 1.0 / (12.0 * h)};
    const double eps[4] = {h, -h, 2.0 * h, -2.0 * h};
    for (int k = 0; k < 4; ++k) {
      Arr<MatsT> s1, s2;
      shifted(eps[k], s1, s2);
      Lag<MatsT> f = lagrangian<MatsT>(sp, s1, s2, l0, &l1, &l2);
      accumulate(f, MatsT(weight[k]), false);
    }
    // <L|R'> = sum l1 r1 + 1/4 sum l2 r2 times the density of the bra <0| alone
    {
      const auto l1d = toDense(l1), r1d = toDense(r1), l2d = toDense(l2), r2d = toDense(r2);
      MatsT lr(0);
      for (size_t k = 0; k < l1d.size(); ++k) lr += l1d[k] * r1d[k];
      for (size_t k = 0; k < l2d.size(); ++k) lr += 0.25 * l2d[k] * r2d[k];
      Lag<MatsT> g1 = lagrangian<MatsT>(sp, t1, t2, MatsT(1), nullptr, nullptr);
      accumulate(g1, lr, false);
    }
    // the singles bra (L2.R1) of the product <0|L R'|
    {
      Arr<MatsT> lt1;
      lt1("a,i") = l2("a,e,i,m") * r1("e,m");
      Lag<MatsT> gs = lagrangian<MatsT>(sp, t1, t2, MatsT(0), &lt1, nullptr);
      accumulate(gs, MatsT(1), false);
    }
    aim::CoupledClusterPairExport out = finish(acc, sp, nFrozenCore, nFrozenVirtual);
    out.denseBytes = need;
    return out;
  }

  template <typename MatsT>
  aim::CoupledClusterPairExport lambdaGroundStateClosedShell(
      const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, const TA::TArray<MatsT> &l1,
      const TA::TArray<MatsT> &l2, size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes) {
    const Spaces spR = spacesOf(t2);
    const size_t no = spR.no, nv = spR.nv;
    const size_t nSpatial = nFrozenCore + no + nv + nFrozenVirtual;
    const size_t need = denseBytesEstimate(2 * (no + nv), 2 * nSpatial, sizeof(MatsT), false, true);
    if (need > budgetBytes) return refusal(tooLarge(2 * (no + nv), 2 * nSpatial, need, budgetBytes, false));
    const Spaces sp = makeSpaces(spinRange(spR.o, 2 * no), spinRange(spR.v, 2 * nv));
    Arr<MatsT> s1 = expandedOne(t1, sp, no, nv), s2 = expandedTwo(t2, sp, no, nv);
    Arr<MatsT> k1 = expandedOne(l1, sp, no, nv), k2 = expandedTwo(l2, sp, no, nv);
    aim::CoupledClusterPairExport so = lambdaGroundState<MatsT>(s1, s2, k1, k2, 2 * nFrozenCore, 2 * nFrozenVirtual,
                                                                budgetBytes);
    if (so.pair.empty()) return so;
    aim::CoupledClusterPairExport out = spinSum(so, nFrozenCore, no, nv, nFrozenVirtual);
    out.denseBytes = need;
    return out;
  }

  template <typename MatsT>
  aim::CoupledClusterPairExport eomStateClosedShell(
      const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, MatsT r0, const TA::TArray<MatsT> &r1,
      const TA::TArray<MatsT> &r2, MatsT l0, const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2,
      size_t nFrozenCore, size_t nFrozenVirtual, size_t budgetBytes) {
    const Spaces spR = spacesOf(t2);
    const size_t no = spR.no, nv = spR.nv;
    const size_t nSpatial = nFrozenCore + no + nv + nFrozenVirtual;
    const size_t need = denseBytesEstimate(2 * (no + nv), 2 * nSpatial, sizeof(MatsT), true, true);
    if (need > budgetBytes) return refusal(tooLarge(2 * (no + nv), 2 * nSpatial, need, budgetBytes, true));
    const Spaces sp = makeSpaces(spinRange(spR.o, 2 * no), spinRange(spR.v, 2 * nv));
    Arr<MatsT> s1 = expandedOne(t1, sp, no, nv), s2 = expandedTwo(t2, sp, no, nv);
    Arr<MatsT> q1 = expandedOne(r1, sp, no, nv), q2 = expandedTwo(r2, sp, no, nv);
    Arr<MatsT> k1 = expandedOne(l1, sp, no, nv), k2 = expandedTwo(l2, sp, no, nv);
    aim::CoupledClusterPairExport so = eomState<MatsT>(s1, s2, r0, q1, q2, l0, k1, k2, 2 * nFrozenCore,
                                                       2 * nFrozenVirtual, budgetBytes);
    if (so.pair.empty()) return so;
    aim::CoupledClusterPairExport out = spinSum(so, nFrozenCore, no, nv, nFrozenVirtual);
    out.denseBytes = need;
    return out;
  }

  namespace {
    /* the one-particle density of the pair construction against the one the one-particle code formed */
    void checkAgainstOneParticle(aim::CoupledClusterPairExport &pair, const std::vector<dcomplex> &gamma1) {
      if (pair.pair.empty()) return;
      if (gamma1.size() != pair.gamma.size()) {
        pair.unavailableReason = "cc_pair_self_check_failed: the one-particle density of the state has " +
            std::to_string(gamma1.size()) + " elements, that of the pair construction " +
            std::to_string(pair.gamma.size());
      } else {
        double worst = 0.0;
        for (size_t k = 0; k < gamma1.size(); ++k) worst = std::max(worst, std::abs(gamma1[k] - pair.gamma[k]));
        pair.selfCheckGammaDifference = worst;
        if (!(worst <= 1.0e-8)) {
          std::ostringstream os;
          os << "cc_pair_self_check_failed: the one-particle density of the pair construction differs from the one "
                "the coupled-cluster code formed by " << std::scientific << std::setprecision(2) << worst;
          pair.unavailableReason = os.str();
        }
      }
      const double nElectrons = [&] {
        double tr = 0.0;
        for (size_t p = 0; p < pair.n; ++p) tr += std::real(pair.gamma[p * pair.n + p]);
        return tr;
      }();
      if (pair.unavailableReason.empty() &&
          !(pair.selfCheckPartialTrace <= 1.0e-8 * (1.0 + std::abs(nElectrons)))) {
        std::ostringstream os;
        os << "cc_pair_self_check_failed: the partial trace of the pair density differs from (N-1) times the one-particle "
              "density by " << std::scientific << std::setprecision(2) << pair.selfCheckPartialTrace;
        pair.unavailableReason = os.str();
      }
      if (!pair.unavailableReason.empty()) {
        pair.pair.clear(); pair.pair.shrink_to_fit();
        pair.gamma.clear(); pair.gamma.shrink_to_fit();
      }
    }
  } // namespace

  template <typename MatsT>
  void storeGroundStatePair(const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, const TA::TArray<MatsT> &l1,
                            const TA::TArray<MatsT> &l2, size_t nFrozenCore, size_t nFrozenVirtual, bool closedShell,
                            const std::vector<dcomplex> &gamma1) {
    if (!aim::coupledClusterPairRequested()) return;
    aim::CoupledClusterPairExport pair = closedShell
        ? lambdaGroundStateClosedShell<MatsT>(t1, t2, l1, l2, nFrozenCore, nFrozenVirtual,
                                              aim::coupledClusterPairBudgetBytes())
        : lambdaGroundState<MatsT>(t1, t2, l1, l2, nFrozenCore, nFrozenVirtual, aim::coupledClusterPairBudgetBytes());
    pair.nativeRoot = -1;
    checkAgainstOneParticle(pair, gamma1);
    aim::storeCoupledClusterPair(std::move(pair));
  }

  template <typename MatsT>
  void storeEomStatePair(int64_t root, const TA::TArray<MatsT> &t1, const TA::TArray<MatsT> &t2, MatsT r0,
                         const TA::TArray<MatsT> &r1, const TA::TArray<MatsT> &r2, MatsT l0,
                         const TA::TArray<MatsT> &l1, const TA::TArray<MatsT> &l2, size_t nFrozenCore,
                         size_t nFrozenVirtual, bool closedShell, const std::vector<dcomplex> &gamma1) {
    if (!aim::coupledClusterPairRequested()) return;
    aim::CoupledClusterPairExport pair = closedShell
        ? eomStateClosedShell<MatsT>(t1, t2, r0, r1, r2, l0, l1, l2, nFrozenCore, nFrozenVirtual,
                                     aim::coupledClusterPairBudgetBytes())
        : eomState<MatsT>(t1, t2, r0, r1, r2, l0, l1, l2, nFrozenCore, nFrozenVirtual,
                          aim::coupledClusterPairBudgetBytes());
    pair.nativeRoot = root;
    checkAgainstOneParticle(pair, gamma1);
    aim::storeCoupledClusterPair(std::move(pair));
  }

  void storePairUnavailable(int64_t root, const std::string &reason) {
    if (!aim::coupledClusterPairRequested()) return;
    aim::CoupledClusterPairExport pair;
    pair.nativeRoot = root;
    pair.unavailableReason = reason;
    aim::storeCoupledClusterPair(std::move(pair));
  }

  // explicit instantiations: the tensors of a real (RHF, real GHF) and of a complex reference
#define CQ_CCPAIR_INSTANTIATE(T)                                                                                   \
  template aim::CoupledClusterPairExport lambdaGroundState<T>(                                                     \
      const TA::TArray<T> &, const TA::TArray<T> &, const TA::TArray<T> &, const TA::TArray<T> &, size_t, size_t,  \
      size_t);                                                                                                     \
  template aim::CoupledClusterPairExport lambdaGroundStateClosedShell<T>(                                          \
      const TA::TArray<T> &, const TA::TArray<T> &, const TA::TArray<T> &, const TA::TArray<T> &, size_t, size_t,  \
      size_t);                                                                                                     \
  template aim::CoupledClusterPairExport eomState<T>(                                                              \
      const TA::TArray<T> &, const TA::TArray<T> &, T, const TA::TArray<T> &, const TA::TArray<T> &, T,            \
      const TA::TArray<T> &, const TA::TArray<T> &, size_t, size_t, size_t);                                       \
  template aim::CoupledClusterPairExport eomStateClosedShell<T>(                                                   \
      const TA::TArray<T> &, const TA::TArray<T> &, T, const TA::TArray<T> &, const TA::TArray<T> &, T,            \
      const TA::TArray<T> &, const TA::TArray<T> &, size_t, size_t, size_t);

  template void storeGroundStatePair<double>(const TA::TArray<double> &, const TA::TArray<double> &,
      const TA::TArray<double> &, const TA::TArray<double> &, size_t, size_t, bool, const std::vector<dcomplex> &);
  template void storeGroundStatePair<dcomplex>(const TA::TArray<dcomplex> &, const TA::TArray<dcomplex> &,
      const TA::TArray<dcomplex> &, const TA::TArray<dcomplex> &, size_t, size_t, bool, const std::vector<dcomplex> &);
  template void storeEomStatePair<double>(int64_t, const TA::TArray<double> &, const TA::TArray<double> &, double,
      const TA::TArray<double> &, const TA::TArray<double> &, double, const TA::TArray<double> &,
      const TA::TArray<double> &, size_t, size_t, bool, const std::vector<dcomplex> &);
  template void storeEomStatePair<dcomplex>(int64_t, const TA::TArray<dcomplex> &, const TA::TArray<dcomplex> &,
      dcomplex, const TA::TArray<dcomplex> &, const TA::TArray<dcomplex> &, dcomplex, const TA::TArray<dcomplex> &,
      const TA::TArray<dcomplex> &, size_t, size_t, bool, const std::vector<dcomplex> &);

  CQ_CCPAIR_INSTANTIATE(double)
  CQ_CCPAIR_INSTANTIATE(dcomplex)

#undef CQ_CCPAIR_INSTANTIATE

} // namespace ccpair
} // namespace ChronusQ

#endif // CQ_HAS_TA
