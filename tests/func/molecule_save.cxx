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

#include <func.hpp>

#include <cxxapi/input.hpp>
#include <cxxapi/options.hpp>
#include <molecule.hpp>

#include <array>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace ChronusQ;

TEST(MOLECULE_SAVE, preserves_continuous_atom_fields) {

  // Functional tests clear persistent constants before each case.
  CQInputFile input(FUNC_INPUT "contract_ref.inp");
  input.parse();
  CQMiscOptions(std::cout, input);
  CQPhysConSetOptions(std::cout, input);

  const std::string fileName = CQTestOut("molecule-save", ".h5");
  std::remove(fileName.c_str());

  SafeFile saveFile(fileName);
  saveFile.createGroup("MOLECULE");

  // Seed the four continuous fields with the legacy integer storage type.
  // Molecule::save must recreate same-shaped datasets with the requested type.
  size_t legacyAtomValue = 1;
  size_t legacyCoordinateValues[3] = {1, 2, 3};
  saveFile.safeWriteData("MOLECULE/NUCLEARCHARGES", &legacyAtomValue, {1});
  saveFile.safeWriteData("MOLECULE/ATOMICMASS", &legacyAtomValue, {1});
  saveFile.safeWriteData("MOLECULE/SLATERRADIUS", &legacyAtomValue, {1});
  saveFile.safeWriteData("MOLECULE/COORDINATES", legacyCoordinateValues, {1, 3});

  std::vector<Atom> atoms;
  atoms.emplace_back(1, -0.375, 2, 2.014101778, 0.73125,
                     std::array<double, 3>{-1.25, 0.375, -2.625});
  Molecule molecule(0, 2, std::move(atoms));
  molecule.save(saveFile);

  const HighFive::DataType doubleType = HighFive::create_and_check_datatype<double>();
  const HighFive::DataType sizeType = HighFive::create_and_check_datatype<size_t>();
  {
    HighFive::File file(fileName, HighFive::File::ReadOnly);

    const std::vector<std::string> doubleDatasets = {
      "MOLECULE/NUCLEARCHARGES",
      "MOLECULE/ATOMICMASS",
      "MOLECULE/SLATERRADIUS",
      "MOLECULE/COORDINATES"
    };
    for (const auto& name : doubleDatasets) {
      EXPECT_EQ(file.getDataSet(name).getDataType(), doubleType) << name;
    }

    EXPECT_EQ(file.getDataSet("MOLECULE/ATOMICNUMBERS").getDataType(), sizeType);
    EXPECT_EQ(file.getDataSet("MOLECULE/MASSNUMBERS").getDataType(), sizeType);

    double nuclearCharge = 0.0;
    double atomicMass = 0.0;
    double slaterRadius = 0.0;
    std::array<double, 3> coordinates{};
    file.getDataSet("MOLECULE/NUCLEARCHARGES").read(&nuclearCharge);
    file.getDataSet("MOLECULE/ATOMICMASS").read(&atomicMass);
    file.getDataSet("MOLECULE/SLATERRADIUS").read(&slaterRadius);
    file.getDataSet("MOLECULE/COORDINATES").read(coordinates.data());

    EXPECT_DOUBLE_EQ(nuclearCharge, -0.375);
    EXPECT_DOUBLE_EQ(atomicMass, 2.014101778);
    EXPECT_DOUBLE_EQ(slaterRadius, 0.73125);
    EXPECT_DOUBLE_EQ(coordinates[0], -1.25);
    EXPECT_DOUBLE_EQ(coordinates[1], 0.375);
    EXPECT_DOUBLE_EQ(coordinates[2], -2.625);

    size_t atomicNumber = 0;
    size_t massNumber = 0;
    file.getDataSet("MOLECULE/ATOMICNUMBERS").read(&atomicNumber);
    file.getDataSet("MOLECULE/MASSNUMBERS").read(&massNumber);
    EXPECT_EQ(atomicNumber, 1);
    EXPECT_EQ(massNumber, 2);
  }

  std::remove(fileName.c_str());
}
