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


#include <chronusq_sys.hpp>
#include <detstringmanager/detstring.hpp>
#include <detstringmanager/excitationlist.hpp>
#include <mcwavefunction/base.hpp>
#include <util/math.hpp>

namespace ChronusQ {
  
  enum ExcitationScheme {
    PRECOMPUTED_CONFIGURATION_DRIVEN_LIST,
    PRECOMPUTED_INTEGRAL_DRIVEN_LIST,  // TODO
    COMPUTING_EXCITATION_ON_THE_FLY    // TODO
  };
  
  class DetStringManager {
  
  protected:  
    
    size_t nE_;
    size_t nOrb_;
    size_t nStr_;
   
    ExcitationScheme scheme_;
  
  public:
    
    typedef std::vector<std::vector<int>> int_matrix; 
    // differentiate with NDet_ in CI class 
    
    // Disable default constructor, 
    // and use default copy and move constructors
    DetStringManager() = delete;
    DetStringManager(const DetStringManager & other): 
        DetStringManager(other.nOrb_, 
        other.nE_, other.scheme_) { };

    DetStringManager(DetStringManager && other):
        DetStringManager(other.nOrb_, 
        other.nE_, other.scheme_) { };

    DetStringManager(size_t nOrb, size_t nE,
        ExcitationScheme scheme):
        nOrb_(nOrb), nE_(nE), scheme_(scheme) {
    };

    virtual ~DetStringManager() { };
    
    // virtual function to do precomputations
    virtual void computeList() = 0;
    
    size_t nElectron() const { return nE_; } 
    size_t nOrbital()  const { return nOrb_; } 
    size_t nString()   const { return nStr_; }
    ExcitationScheme scheme() const { return scheme_; }

    // helper functions to handle string addressing for single graph
    int_matrix buildAddressingArray(size_t, size_t) const;
    int_matrix buildDeAddressingArray(size_t, size_t) const ;
    int_matrix buildDeAddressingArray(int_matrix &) const;
    size_t detString2Address(std::vector<size_t> &, int_matrix &) const;
    size_t detString2Address(bool *, int_matrix &) const;
    std::vector<size_t> address2DetString(size_t, int_matrix &, int_matrix &) const;
    DetString address2DetString(size_t, size_t, int_matrix &, int_matrix &) const;
    
    // helper functions for computing excitation list
    void computeSingleString1eExcitationList(DetString &, int *, size_t, size_t, int_matrix &) const; 
    ExcitationList computeIntraCASExcitationList(size_t, size_t, int_matrix &) const;
    
    void computeTwoString1eExcitationList(DetString &, DetString &, int *,
                    int, bool, int_matrix &, int_matrix &) const;
    ExcitationList computeInterCASExcitationList(size_t, size_t, size_t, size_t,
                    int, bool, int_matrix &, int_matrix &) const;

    // helper functions to initialize integer vectors
    int_matrix init_int_matrix(size_t d1, size_t d2, int val) const {
      return int_matrix(d1, std::vector<int>(d2, val)); };

  }; // class DetStringManager

  class CASStringManager: public DetStringManager {
  
  protected:

    std::shared_ptr<ExcitationList> exList_; 
    int_matrix addrArray_;  

  public:
    CASStringManager()                         = delete;
    CASStringManager(const CASStringManager &) = default;
    CASStringManager(CASStringManager &&)      = default;
    
    CASStringManager(size_t nOrb, size_t nE,
        ExcitationScheme scheme = PRECOMPUTED_CONFIGURATION_DRIVEN_LIST):
        DetStringManager(nOrb, nE, scheme) {
      addrArray_ = this->buildAddressingArray(nE, nOrb);
    }   
    
    ~CASStringManager() { dealloc(); }
    
    std::shared_ptr<const ExcitationList> excitationList() const { return exList_; }
     
    void computeList();
    int_matrix & get_addrArray(){return addrArray_;};
    
    void dealloc() { exList_ = nullptr; }

  }; // class CASStringManager

  class RASStringManager: public DetStringManager {

  protected:

    std::vector<size_t> nActO_; // number of orbitals in RAS 1/2/3 spaces
    std::unordered_map<std::string,
                       std::shared_ptr<ExcitationList>> exList_;
    size_t nCat_; // total number of string categories for RAS
    size_t mxHole_; // maximum number of holes in RAS 1
    size_t mxElec_; // maximum number of electrons in RAS 3
    std::vector<std::vector<size_t>> LCat_; // number of strings in each space for each category, NCat by 4;
    
  public:
    RASStringManager()                         = delete;
    RASStringManager(const RASStringManager &) = default;
    RASStringManager(RASStringManager &&)      = default;

    RASStringManager(std::vector<size_t> nActO, size_t nE,
	                 size_t mxHole, size_t mxElec,
          ExcitationScheme scheme = PRECOMPUTED_CONFIGURATION_DRIVEN_LIST):
	  nActO_(nActO), mxHole_(mxHole), mxElec_(mxElec),
      DetStringManager(std::accumulate(nActO.begin(), nActO.end(), 0),
      nE, scheme) {

      nCat_ = (mxHole_+1) * (mxElec_+1);
      this->genLCat();
    }
 
    ~RASStringManager() { };

    std::vector<std::vector<size_t>> LCategory() const { return LCat_; }
    size_t nCategory() const { return nCat_; }
    size_t maxHole() const { return mxHole_; }
    size_t maxElectron() const { return mxElec_; }

    std::string mapKey(size_t, size_t, size_t, size_t) const;

    std::shared_ptr<const ExcitationList> find_exlist(size_t, size_t, size_t, size_t) const;

    void genLCat();

    void computeList();

    //void dealloc() { exList_ = nullptr; }

  }; // class RASStringManager

  struct GASSubspace {
    size_t nOrbitals = 0;  /// < Number of orbitals in this GAS subspace
    size_t minElec   = 0;  /// < Minimum cumulative or subspace electron count
    size_t maxElec   = 0;  /// < Maximum cumulative or subspace electron count
    size_t nRefElec  = 0;  /// < Reference electron count in this subspace
  };

  struct GASCategory {
    std::vector<size_t> occ;
    std::vector<size_t> strides;
    std::vector<size_t> nSubStr;
    size_t nStrings = 0;
    size_t offset = 0;
    bool isValid = false;
  };

  struct GASSubspaceSingleEx {
    size_t p = 0;
    size_t q = 0;
    size_t destStr = 0;
    int sign = 1;
  };

  struct GASSubspaceStepEx {
    size_t orb = 0;
    size_t destStr = 0;
    int sign = 1;
  };

  struct GASSubspaceTable {
    size_t nOrb = 0;
    size_t nE = 0;
    size_t nStr = 0;
    DetStringManager::int_matrix addrArray;
    DetStringManager::int_matrix deAddrArray;
    std::vector<std::vector<GASSubspaceSingleEx>> intra;
    std::vector<std::vector<GASSubspaceStepEx>> ann;
    std::vector<std::vector<GASSubspaceStepEx>> cre;
  };

  class GASStringManager: public DetStringManager {

  protected:
    std::vector<GASSubspace> gasSpaces_;
    std::vector<size_t> orbOffsets_;
    bool isSpinor_ = false;
    size_t nValidCat_ = 0;
    size_t nInterStr_ = 0;
    std::vector<GASCategory> categories_; // [0..nValidCat_-1] valid, [nValidCat_..] 1-hop intermediates
    std::unordered_map<std::string, size_t> catKeyToIdx_;
    std::map<std::pair<size_t, size_t>, GASSubspaceTable> subTables_;

    void buildSubspaceTable(size_t nOrb, size_t nE);
    std::string makeCatKey(const std::vector<size_t> &occ) const;
    size_t registerCategory(const std::vector<size_t> &occ, bool valid, size_t &validOffset, size_t &interOffset);

  public:
    GASStringManager() = delete;
    GASStringManager(const GASStringManager &) = default;
    GASStringManager(GASStringManager &&) = default;

    GASStringManager(const std::vector<GASSubspace> &gasSpaces, size_t nE, bool isSpinor,
        ExcitationScheme scheme = PRECOMPUTED_CONFIGURATION_DRIVEN_LIST):
        DetStringManager(
          std::accumulate(gasSpaces.begin(), gasSpaces.end(), size_t(0),
            [](size_t s, const GASSubspace &g) { return s + g.nOrbitals; }),
          nE, scheme),
        gasSpaces_(gasSpaces), isSpinor_(isSpinor) {
      if (gasSpaces_.empty() || gasSpaces_.size() > 8)
        CErr("GASStringManager requires 1 <= N_GAS <= 8 subspaces");
      orbOffsets_.resize(gasSpaces_.size(), 0);
      for (size_t g = 1; g < gasSpaces_.size(); g++)
        orbOffsets_[g] = orbOffsets_[g - 1] + gasSpaces_[g - 1].nOrbitals;
      nStr_ = 0;
    }

    ~GASStringManager() = default;

    const std::vector<GASSubspace> &gasSpaces() const { return gasSpaces_; }
    const std::vector<size_t> &orbOffsets() const { return orbOffsets_; }
    const std::vector<GASCategory> &categories() const { return categories_; }
    size_t nValidCategories() const { return nValidCat_; }
    size_t nTotalCategories() const { return categories_.size(); }
    size_t nInterStrings() const { return nInterStr_; }
    bool isSpinor() const { return isSpinor_; }
    const GASSubspaceTable &subspaceTable(size_t nOrb, size_t nE) const {
      return subTables_.at({nOrb, nE});
    }
    std::vector<size_t> occupiedOrbitals(size_t iCat, size_t localStr) const;

    template <typename Callback>
    void visitSingleExcitations(size_t iCat, size_t localStr, bool allowIntermediateCat, Callback &&cb) const;

    void computeList() override;
  }; // class GASStringManager


}; // namespace ChronusQ
