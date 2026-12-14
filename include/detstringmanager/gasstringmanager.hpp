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
#pragma once

#include <detstringmanager.hpp>
#include <detstringmanager/stringpermutator.hpp>

namespace ChronusQ {

  inline std::string GASStringManager::makeCatKey(const std::vector<size_t> &occ) const {
    std::string k;
    for (size_t i = 0; i < occ.size(); i++) {
      if (i > 0) k.push_back('-');
      k += std::to_string(occ[i]);
    }
    return k;
  }

  inline void GASStringManager::buildSubspaceTable(size_t nOrb, size_t nE) {
    auto key = std::make_pair(nOrb, nE);
    if (subTables_.count(key)) return;

    GASSubspaceTable tbl;
    tbl.nOrb = nOrb;
    tbl.nE   = nE;
    tbl.nStr = (nOrb == 0) ? (nE == 0 ? 1ul : 0ul) : Comb(nOrb, nE);
    if (nOrb > 0) {
      tbl.addrArray   = this->buildAddressingArray(nE, nOrb);
      tbl.deAddrArray = this->buildDeAddressingArray(tbl.addrArray);
    }
    tbl.intra.resize(tbl.nStr);
    tbl.ann.resize(tbl.nStr);
    tbl.cre.resize(tbl.nStr);

    if (tbl.nStr == 0 || nOrb == 0) {
      subTables_.emplace(key, std::move(tbl));
      return;
    }

    int_matrix addrMinus = (nE > 0) ? this->buildAddressingArray(nE - 1, nOrb) : int_matrix{};
    int_matrix addrPlus  = (nE < nOrb) ? this->buildAddressingArray(nE + 1, nOrb) : int_matrix{};

    if (nE == 0) {
      // Single empty string: creation only
      for (size_t p = 0; p < nOrb; p++) {
        std::vector<size_t> occPlus{p};
        size_t dest = this->detString2Address(occPlus, addrPlus);
        tbl.cre[0].push_back({p, dest, 1});
      }
      subTables_.emplace(key, std::move(tbl));
      return;
    }

    StringPermutator perm(nOrb, nE);
    size_t iStr = 0;
    while (iStr != perm.maxNString()) {
      const auto &occ = perm.permutedPositions();
      std::vector<bool> isOcc(nOrb, false);
      for (size_t o : occ) isOcc[o] = true;

      // Diagonal E_{pp} and intra-subspace E_{pq} (p != q)
      for (size_t iPos = 0; iPos < occ.size(); iPos++) {
        size_t q = occ[iPos];
        tbl.intra[iStr].push_back({q, q, iStr, 1});

        // Annihilation (nE -> nE - 1)
        {
          std::vector<size_t> occRed;
          occRed.reserve(nE - 1);
          for (size_t k = 0; k < occ.size(); k++)
            if (k != iPos) occRed.push_back(occ[k]);
          size_t destAnn = (nE == 1) ? 0ul : this->detString2Address(occRed, addrMinus);
          int sgnAnn = (iPos % 2 == 0) ? 1 : -1;
          tbl.ann[iStr].push_back({q, destAnn, sgnAnn});

          // Off-diagonal intra excitation q -> p
          for (size_t p = 0; p < nOrb; p++) {
            if (isOcc[p]) continue;
            std::vector<size_t> occNew;
            occNew.reserve(nE);
            size_t insIdx = 0;
            bool inserted = false;
            for (size_t val : occRed) {
              if (!inserted && p < val) {
                insIdx = occNew.size();
                occNew.push_back(p);
                inserted = true;
              }
              occNew.push_back(val);
            }
            if (!inserted) {
              insIdx = occNew.size();
              occNew.push_back(p);
            }
            size_t destIntra = this->detString2Address(occNew, tbl.addrArray);
            int sgnCre = (insIdx % 2 == 0) ? 1 : -1;
            tbl.intra[iStr].push_back({p, q, destIntra, sgnAnn * sgnCre});
          }
        }
      }

      // Creation (nE -> nE + 1)
      if (nE < nOrb) {
        for (size_t p = 0; p < nOrb; p++) {
          if (isOcc[p]) continue;
          std::vector<size_t> occPlus;
          occPlus.reserve(nE + 1);
          size_t insIdx = 0;
          bool inserted = false;
          for (size_t val : occ) {
            if (!inserted && p < val) {
              insIdx = occPlus.size();
              occPlus.push_back(p);
              inserted = true;
            }
            occPlus.push_back(val);
          }
          if (!inserted) {
            insIdx = occPlus.size();
            occPlus.push_back(p);
          }
          size_t destCre = this->detString2Address(occPlus, addrPlus);
          int sgnCre = (insIdx % 2 == 0) ? 1 : -1;
          tbl.cre[iStr].push_back({p, destCre, sgnCre});
        }
      }

      iStr = perm.next();
    }

    subTables_.emplace(key, std::move(tbl));
  }

  inline size_t GASStringManager::registerCategory(
      const std::vector<size_t> &occ, bool valid,
      size_t &validOffset, size_t &interOffset) {
    std::string key = makeCatKey(occ);
    auto it = catKeyToIdx_.find(key);
    if (it != catKeyToIdx_.end()) return it->second;

    size_t nG = gasSpaces_.size();
    GASCategory cat;
    cat.occ = occ;
    cat.strides.resize(nG, 1);
    cat.nSubStr.resize(nG, 1);
    cat.isValid = valid;

    size_t stride = 1;
    for (size_t g = 0; g < nG; g++) {
      buildSubspaceTable(gasSpaces_[g].nOrbitals, occ[g]);
      cat.strides[g] = stride;
      cat.nSubStr[g] = subTables_.at({gasSpaces_[g].nOrbitals, occ[g]}).nStr;
      stride *= cat.nSubStr[g];
    }
    cat.nStrings = stride;
    if (valid) {
      cat.offset = validOffset;
      validOffset += cat.nStrings;
    } else {
      cat.offset = interOffset;
      interOffset += cat.nStrings;
    }

    size_t idx = categories_.size();
    categories_.push_back(std::move(cat));
    catKeyToIdx_.emplace(std::move(key), idx);
    return idx;
  }

  inline void GASStringManager::computeList() {
    categories_.clear();
    catKeyToIdx_.clear();
    subTables_.clear();

    const size_t nG = gasSpaces_.size();
    std::vector<size_t> minSub(nG, 0), maxSub(nG, 0);
    for (size_t g = 0; g < nG; g++) {
      size_t nO = gasSpaces_[g].nOrbitals;
      size_t mn = gasSpaces_[g].minElec;
      size_t mx = gasSpaces_[g].maxElec;
      if (isSpinor_) {
        minSub[g] = std::min(mn, nO);
        maxSub[g] = std::min(mx, nO);
      } else {
        minSub[g] = (mn > nO) ? (mn - nO) : 0;
        maxSub[g] = std::min(mx, nO);
      }
    }

    size_t validOffset = 0;
    size_t dummyInter  = 0;
    std::vector<size_t> curOcc(nG, 0);
    std::vector<std::vector<size_t>> validOccs;

    std::function<void(size_t, size_t)> enumValid = [&](size_t g, size_t remE) {
      if (g + 1 == nG) {
        if (remE >= minSub[g] && remE <= maxSub[g]) {
          curOcc[g] = remE;
          validOccs.push_back(curOcc);
        }
        return;
      }
      size_t lo = std::max(minSub[g], size_t(0));
      size_t hi = std::min(maxSub[g], remE);
      for (size_t e = lo; e <= hi; e++) {
        curOcc[g] = e;
        enumValid(g + 1, remE - e);
      }
    };
    enumValid(0, this->nE_);

    for (const auto &occ : validOccs)
      registerCategory(occ, true, validOffset, dummyInter);

    this->nStr_     = validOffset;
    this->nValidCat_ = categories_.size();

    // Register 1-hop intermediate categories for completeness of E_{pq} E_{rs}
    size_t interOffset = validOffset;
    for (size_t iCat = 0; iCat < nValidCat_; iCat++) {
      auto baseOcc = categories_[iCat].occ;
      for (size_t a = 0; a < nG; a++) {
        if (baseOcc[a] >= gasSpaces_[a].nOrbitals) continue;
        for (size_t b = 0; b < nG; b++) {
          if (a == b || baseOcc[b] == 0) continue;
          auto hopOcc = baseOcc;
          hopOcc[a] += 1;
          hopOcc[b] -= 1;
          registerCategory(hopOcc, false, validOffset, interOffset);
        }
      }
    }
    this->nInterStr_ = interOffset;
  }

  inline std::vector<size_t> GASStringManager::occupiedOrbitals(size_t iCat, size_t localStr) const {
    const auto &cat = categories_[iCat];
    std::vector<size_t> result;
    result.reserve(this->nE_);
    for (size_t g = 0; g < gasSpaces_.size(); g++) {
      size_t ng = cat.occ[g];
      if (ng == 0) continue;
      size_t subIdx = (localStr / cat.strides[g]) % cat.nSubStr[g];
      auto tblIt = subTables_.find({gasSpaces_[g].nOrbitals, ng});
      auto aArr = tblIt->second.addrArray;
      auto dArr = tblIt->second.deAddrArray;
      auto locOcc = this->address2DetString(subIdx, aArr, dArr);
      for (size_t o : locOcc) result.push_back(orbOffsets_[g] + o);
    }
    return result;
  }

  template <typename Callback>
  inline void GASStringManager::visitSingleExcitations(
      size_t iCat, size_t localStr, bool allowIntermediateCat, Callback &&cb) const {
    const auto &cat = categories_[iCat];
    const size_t nG = gasSpaces_.size();
    std::vector<size_t> subIdx(nG, 0);
    for (size_t g = 0; g < nG; g++)
      subIdx[g] = (localStr / cat.strides[g]) % cat.nSubStr[g];

    // 1. Intra-GAS excitations (same category)
    if (allowIntermediateCat || cat.isValid) {
      for (size_t g = 0; g < nG; g++) {
        if (cat.occ[g] == 0) continue;
        const auto &tbl = subTables_.at({gasSpaces_[g].nOrbitals, cat.occ[g]});
        size_t baseRest = localStr - subIdx[g] * cat.strides[g];
        size_t orbOff = orbOffsets_[g];
        for (const auto &ex : tbl.intra[subIdx[g]]) {
          size_t destLocal = baseRest + ex.destStr * cat.strides[g];
          cb(orbOff + ex.p, orbOff + ex.q, iCat, destLocal, ex.sign);
        }
      }
    }

    // 2. Inter-GAS excitations (b -> a, a != b)
    std::vector<size_t> hopOcc(nG);
    for (size_t b = 0; b < nG; b++) {
      if (cat.occ[b] == 0) continue;
      const auto &tblB = subTables_.at({gasSpaces_[b].nOrbitals, cat.occ[b]});
      for (size_t a = 0; a < nG; a++) {
        if (a == b || cat.occ[a] >= gasSpaces_[a].nOrbitals) continue;
        hopOcc = cat.occ;
        hopOcc[b] -= 1;
        hopOcc[a] += 1;
        auto it = catKeyToIdx_.find(makeCatKey(hopOcc));
        if (it == catKeyToIdx_.end()) continue;
        size_t destCatIdx = it->second;
        if (!allowIntermediateCat && !categories_[destCatIdx].isValid) continue;
        const auto &destCat = categories_[destCatIdx];

        // Parity of electrons passed between subspaces
        size_t passE = 0;
        if (a < b) {
          for (size_t g = a; g < b; g++) passE += cat.occ[g];
        } else {
          passE = 1;
          for (size_t g = b; g < a; g++) passE += cat.occ[g];
        }
        int interSign = (passE % 2 == 0) ? 1 : -1;

        size_t baseDest = 0;
        for (size_t g = 0; g < nG; g++) {
          if (g != a && g != b) baseDest += subIdx[g] * destCat.strides[g];
        }

        const auto &tblA = subTables_.at({gasSpaces_[a].nOrbitals, cat.occ[a]});
        size_t offA = orbOffsets_[a];
        size_t offB = orbOffsets_[b];
        for (const auto &exB : tblB.ann[subIdx[b]]) {
          size_t partB = baseDest + exB.destStr * destCat.strides[b];
          for (const auto &exA : tblA.cre[subIdx[a]]) {
            size_t destLocal = partB + exA.destStr * destCat.strides[a];
            cb(offA + exA.orb, offB + exB.orb, destCatIdx, destLocal,
               interSign * exB.sign * exA.sign);
          }
        }
      }
    }
  }

}; // namespace ChronusQ
