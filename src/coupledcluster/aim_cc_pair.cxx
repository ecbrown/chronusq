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
#include <aim/aim_cc_pair.hpp>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

namespace ChronusQ {
namespace aim {

  namespace {
    std::mutex &pairMutex() {
      static std::mutex m;
      return m;
    }
    std::vector<CoupledClusterPairExport> &pairStore() {
      static std::vector<CoupledClusterPairExport> store;
      return store;
    }
  } // namespace

  void storeCoupledClusterPair(CoupledClusterPairExport &&pair) {
    std::lock_guard<std::mutex> lock(pairMutex());
    auto &store = pairStore();
    for (auto &entry : store)
      if (entry.nativeRoot == pair.nativeRoot) { entry = std::move(pair); return; }
    store.push_back(std::move(pair));
  }

  const CoupledClusterPairExport *findCoupledClusterPair(int64_t nativeRoot) {
    std::lock_guard<std::mutex> lock(pairMutex());
    for (const auto &entry : pairStore())
      if (entry.nativeRoot == nativeRoot) return &entry;
    return nullptr;
  }

  void clearCoupledClusterPairs() {
    std::lock_guard<std::mutex> lock(pairMutex());
    pairStore().clear();
    pairStore().shrink_to_fit();
  }

  bool coupledClusterPairRequested() {
    const char *v = std::getenv("CHRONUSQ_AIM_CC_PAIR");
    return v == nullptr || std::strcmp(v, "0") != 0;
  }

  size_t coupledClusterPairBudgetBytes() {
    double gigabytes = 4.0;
    if (const char *v = std::getenv("CHRONUSQ_AIM_CC_PAIR_MEMORY_GB")) {
      char *end = nullptr;
      const double x = std::strtod(v, &end);
      if (end != v && x > 0.0 && x < 4096.0) gigabytes = x;
    }
    return static_cast<size_t>(gigabytes * 1024.0 * 1024.0 * 1024.0);
  }

} // namespace aim
} // namespace ChronusQ
