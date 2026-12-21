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
#include <cxxapi/boilerplate.hpp>
#include <physcon.hpp>

#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>
#if defined(CHRONUSQ_TEST_USE_MKL)
#include <mkl_service.h>
#endif
// Workaround to intel compiler bug that breaks libint ERIs
#if !LIBINT2_CONSTEXPR_STATICS
  #include <libint2/statics_definition.h>
#endif

// GTest header
#include <gtest/gtest.h>

// UT Headers
#ifdef CQ_FUNC_TEST
  #include <func.hpp>
#endif

namespace ChronusQ::CQExclusivelyDuringTesting {

  /**
   *  \brief Return every physical constant to its unset state.
   */
  void clearAllPhysicalConstants() {

    for( auto *constant : PersistentConstant::registry() ) constant->clear();

  };

}

/**
 *  \brief Unset the physical constants before each test.
 */
struct PhysicalConstantsReset : public ::testing::EmptyTestEventListener {

  void OnTestStart(const ::testing::TestInfo &) override {
    ChronusQ::CQExclusivelyDuringTesting::clearAllPhysicalConstants();
  }

};

namespace {

bool parseTestThreadCount(const char *name, const char *text, int &count) {

  if (text == nullptr || *text == '\0') {
    std::cerr << "Invalid " << name
              << ": expected a base-10 integer in [1, INT_MAX]."
              << std::endl;
    return false;
  }

  for (const char *digit = text; *digit != '\0'; ++digit) {
    if (*digit < '0' || *digit > '9') {
      std::cerr << "Invalid " << name << "='" << text
                << "': expected a base-10 integer in [1, INT_MAX]."
                << std::endl;
      return false;
    }
  }

  errno = 0;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(text, &end, 10);
  if (errno == ERANGE || end == text || *end != '\0' || parsed == 0 ||
      parsed > static_cast<unsigned long>(std::numeric_limits<int>::max())) {
    std::cerr << "Invalid " << name << "='" << text
              << "': expected a base-10 integer in [1, INT_MAX]."
              << std::endl;
    return false;
  }

  count = static_cast<int>(parsed);
  return true;
}

} // namespace

int main(int argc, char **argv) {

  // CHRONUSQ_TEST_THREADS overrides scalar OMP_NUM_THREADS for test jobs.
  // With both unset, initialize() retains its serial default of one thread.
  const char *smpValue = std::getenv("CHRONUSQ_TEST_THREADS");
  const char *smpName = "CHRONUSQ_TEST_THREADS";
  if (smpValue == nullptr) {
    smpValue = std::getenv("OMP_NUM_THREADS");
    smpName = "OMP_NUM_THREADS";
  }

  const char *laValue = std::getenv("CHRONUSQ_TEST_BLAS_THREADS");
  int smpThreads = 1;
  int laThreads = 1;
  if (smpValue != nullptr && !parseTestThreadCount(smpName, smpValue, smpThreads))
    return EXIT_FAILURE;
  if (laValue != nullptr &&
      !parseTestThreadCount("CHRONUSQ_TEST_BLAS_THREADS", laValue, laThreads))
    return EXIT_FAILURE;

  // Call CQ::initialize only once
  ChronusQ::initialize();

  // Keep the upstream serial default unless a test-thread override is explicit.
  // Set BLAS independently because SetNumThreads also changes the BLAS pool.
  if (smpValue != nullptr)
    ChronusQ::SetNumThreads(static_cast<size_t>(smpThreads));
  ChronusQ::SetLAThreads(static_cast<size_t>(laThreads));
  if (smpValue != nullptr || laValue != nullptr) {
#if defined(CHRONUSQ_TEST_USE_MKL)
    mkl_set_num_threads(laThreads);
    std::cout << "ChronusQ test threads: OpenMP=" << ChronusQ::GetNumThreads()
              << " BLAS=" << mkl_get_max_threads() << std::endl;
#elif defined(_CQ_OPENBLAS)
    std::cout << "ChronusQ test threads: OpenMP=" << ChronusQ::GetNumThreads()
              << " BLAS=" << ChronusQ::GetLAThreads() << std::endl;
#else
    std::cout << "ChronusQ test threads: OpenMP=" << ChronusQ::GetNumThreads()
              << " BLAS=unreported" << std::endl;
#endif
  }

#if defined(_CQ_GENERATE_TESTS) && defined(CQ_FUNC_TEST)
  // Register contraction environment
  ::testing::Environment * const contr_env = 
     ::testing::AddGlobalTestEnvironment(new ChronusQ::ContractEnvironment);
#endif

  ::testing::TestEventListeners& listeners =
      ::testing::UnitTest::GetInstance()->listeners();

  // Each test brings its own physical constants
  listeners.Append(new PhysicalConstantsReset);

#ifdef CQ_ENABLE_MPI
  // Only get print from root
  if(ChronusQ::MPIRank(MPI_COMM_WORLD) != 0) {
      delete listeners.Release(listeners.default_result_printer());
  }
#endif

  // Init GT and run tests
  ::testing::InitGoogleTest(&argc, argv);
  auto gt_return = RUN_ALL_TESTS();

  // Call CQ::finalize only once
  ChronusQ::finalize();

  return gt_return; // return GT result
}
