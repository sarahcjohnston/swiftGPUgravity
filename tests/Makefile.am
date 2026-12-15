# This file is part of SWIFT.
# Copyright (c) 2015 schaller@strw.leidenuniv.nl.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# Add the source directory and the non-standard paths to the included library headers to CFLAGS
AM_CFLAGS = -I$(top_srcdir)/src $(HDF5_CPPFLAGS) $(GSL_INCS) $(FFTW_INCS) $(NUMA_INCS) $(CHEALPIX_CFLAGS)

# Libraries every test needs on top of the SWIFT library itself
COMMON_LIBS = $(HDF5_LDFLAGS) $(HDF5_LIBS) $(FFTW_LIBS) $(NUMA_LIBS) $(TCMALLOC_LIBS) $(JEMALLOC_LIBS) $(TBBMALLOC_LIBS) $(GRACKLE_LIBS) $(GSL_LIBS) $(PROFILER_LIBS) $(CHEALPIX_LIBS)

if HAVECSDS
COMMON_LIBS += ../csds/src/.libs/libcsds_writer.a
endif

AM_LDFLAGS = ../src/.libs/libswiftsim.a $(COMMON_LIBS)

# List of programs and scripts to run in the test suite
TESTS = testGreetings testMaths testReading.sh testKernel testKernelAccuracy \
        testKernelLongGrav \
        testActivePair.sh test27cells.sh test27cellsPerturbed.sh testExp \
        testParser.sh test125cells.sh test125cellsPerturbed.sh testFFT \
        testAdiabaticIndex testRandom testRandomSpacing testRandomPoisson testErfc \
        testThreadpool testDump testCSDS testInteractions.sh \
        testGravityDerivatives testPeriodicBC.sh testPeriodicBCPerturbed.sh \
        testPotentialSelf testPotentialPair testEOS testUtilities testSelectOutput.sh \
        testCbrt testCosmologyAccuracy testRandomCone testOutputList testFormat.sh \
        test27cellsStars.sh test27cellsStarsPerturbed.sh testHydroMPIrules \
        testAtomic testGravitySpeed testMeshGravityRebuildCheck testNeutrinoCosmology.sh \
        testNeutrinoFermiDirac \
        testLog testDistance testTimeline  # testMatrixInversion

# List of test programs to compile
check_PROGRAMS = testGreetings testReading testTimeIntegration testKernelLongGrav \
		 testActivePair test27cells test27cells_subset test125cells testParser \
         testKernel testKernelAccuracy testFFT testInteractions testMaths \
         testRandom testExp \
         testSymmetry testDistance testThreadpool testRandomSpacing testErfc \
         testAdiabaticIndex testRiemannExact testRiemannTRRS testRandomPoisson testRandomCone \
         testRiemannHLLC testMatrixInversion testDump testCSDS \
		 testPeriodicBC testGravityDerivatives testPotentialSelf testPotentialPair testEOS \
		 testUtilities testSelectOutput testCbrt testCosmologyAccuracy testOutputList \
		 test27cellsStars test27cellsStars_subset testCooling testComovingCooling testFeedback \
		 testHashmap testAtomic testHydroMPIrules testGravitySpeed testMeshGravityRebuildCheck \
		 testNeutrinoCosmology \
		 testNeutrinoFermiDirac testLog testTimeline

# Rebuild tests when SWIFT is updated.
$(check_PROGRAMS): ../src/.libs/libswiftsim.a

# Sources for the individual programs
testGreetings_SOURCES = testGreetings.c

testMaths_SOURCES = testMaths.c

testMeshGravityRebuildCheck_SOURCES = testMeshGravityRebuildCheck.c

testAtomic_SOURCES = testAtomic.c

testRandom_SOURCES = testRandom.c

testRandomPoisson_SOURCES = testRandomPoisson.c

testRandomSpacing_SOURCES = testRandomSpacing.c

testRandomCone_SOURCES = testRandomCone.c

testReading_SOURCES = testReading.c

testSelectOutput_SOURCES = testSelectOutput.c

testCosmologyAccuracy_SOURCES = testCosmologyAccuracy.c

testOutputList_SOURCES = testOutputList.c

testDistance_SOURCES = testDistance.c

testSymmetry_SOURCES = testSymmetry.c

# Added because of issues using memcmp on clang 4.x
testSymmetry_CFLAGS = $(AM_CFLAGS) -fno-builtin-memcmp

testNeutrinoCosmology_SOURCES = testNeutrinoCosmology.c

testNeutrinoFermiDirac_SOURCES = testNeutrinoFermiDirac.c

testTimeIntegration_SOURCES = testTimeIntegration.c

testActivePair_SOURCES = testActivePair.c

test27cells_SOURCES = test27cells.c

test27cells_subset_SOURCES = test27cells.c

test27cells_subset_CFLAGS = $(AM_CFLAGS) -DTEST_DOSELF_SUBSET -DTEST_DOPAIR_SUBSET

test27cellsStars_SOURCES = test27cellsStars.c

test27cellsStars_subset_SOURCES = test27cellsStars.c

test27cellsStars_subset_CFLAGS = $(AM_CFLAGS) -DTEST_DOSELF_SUBSET -DTEST_DOPAIR_SUBSET

testPeriodicBC_SOURCES = testPeriodicBC.c

test125cells_SOURCES = test125cells.c

testParser_SOURCES = testParser.c

testKernel_SOURCES = testKernel.c

testKernelAccuracy_SOURCES = testKernelAccuracy.c

testKernelLongGrav_SOURCES = testKernelLongGrav.c

testFFT_SOURCES = testFFT.c

testInteractions_SOURCES = testInteractions.c

testAdiabaticIndex_SOURCES = testAdiabaticIndex.c

testRiemannExact_SOURCES = testRiemannExact.c

testRiemannTRRS_SOURCES = testRiemannTRRS.c

testRiemannHLLC_SOURCES = testRiemannHLLC.c

testMatrixInversion_SOURCES = testMatrixInversion.c

testThreadpool_SOURCES = testThreadpool.c

testDump_SOURCES = testDump.c

testCSDS_SOURCES = testCSDS.c

testExp_SOURCES = testExp.c

testErfc_SOURCES = testErfc.c

testGravityDerivatives_SOURCES = testGravityDerivatives.c

testGravitySpeed_SOURCES = testGravitySpeed.c

testPotentialSelf_SOURCES = testPotentialSelf.c

testPotentialPair_SOURCES = testPotentialPair.c

testEOS_SOURCES = testEOS.c

testUtilities_SOURCES = testUtilities.c

testCooling_SOURCES = testCooling.c

testComovingCooling_SOURCES = testComovingCooling.c

testFeedback_SOURCES = testFeedback.c

testHashmap_SOURCES = testHashmap.c

testLog_SOURCES = testLog.c

testTimeline_SOURCES = testTimeline.c

testHydroMPIrules_SOURCES = testHydroMPIrules.c

# Tests that need an MPI launcher. Built with the MPI library and run through
# the wrapper script (which skips them when no mpirun is available).
if HAVEMPI
TESTS += testCustomMPI.sh
check_PROGRAMS += testCustomMPI
testCustomMPI_SOURCES = testCustomMPI.c
testCustomMPI_CFLAGS = $(AM_CFLAGS) -DWITH_MPI
# The MPI library pulls in the same extra dependencies as the swift_mpi binary
testCustomMPI_LDFLAGS = ../src/.libs/libswiftsim_mpi.a $(COMMON_LIBS) $(PARMETIS_LIBS) $(METIS_LIBS) $(FFTW_MPI_LIBS) $(VELOCIRAPTOR_MPI_LIBS) $(MPI_THREAD_LIBS)
EXTRA_testCustomMPI_DEPENDENCIES = ../src/.libs/libswiftsim_mpi.a
endif

# Files necessary for distribution
EXTRA_DIST = testReading.sh makeInput.py testActivePair.sh \
             test27cells.sh test27cellsPerturbed.sh testParser.sh testPeriodicBC.sh \
             testPeriodicBCPerturbed.sh test125cells.sh test125cellsPerturbed.sh testParserInput.yaml \
             difffloat.py tolerance_125_normal.dat tolerance_125_perturbed.dat \
             tolerance_27_normal.dat tolerance_27_perturbed.dat tolerance_27_perturbed_h.dat tolerance_27_perturbed_h2.dat \
             tolerance_testInteractions.dat tolerance_pair_active.dat tolerance_pair_force_active.dat \
             fft_params.yml tolerance_periodic_BC_normal.dat tolerance_periodic_BC_perturbed.dat \
             testEOS_plot.sh testSelectOutput.sh selectOutput.yml selectOutputParameters.yml testSelectOutput.py \
             output_list_params.yml output_list_time.txt output_list_redshift.txt \
             output_list_scale_factor.txt testEOS_plot.sh \
             test27cellsStars.sh test27cellsStarsPerturbed.sh star_tolerance_27_normal.dat \
             star_tolerance_27_perturbed.dat star_tolerance_27_perturbed_h.dat star_tolerance_27_perturbed_h2.dat \
             testNeutrinoCosmology.dat testNeutrinoCosmology.sh testCustomMPI.sh

# GPU builds: SWIFT's headers include the GPU runtime headers and the library
# calls the GPU launch code, so every test needs the GPU include path and the
# device objects of the swift binary (built in the top directory).
if HAVEGPU
AM_CFLAGS += $(GPU_CPPFLAGS)
GPU_SWIFT_OBJECTS = $(top_builddir)/gpu_grav.o $(top_builddir)/gpu_hydro.o \
                    $(addprefix $(top_builddir)/,$(GPU_DLINK_OBJECT))
COMMON_LIBS += $(GPU_SWIFT_OBJECTS) $(GPU_LDFLAGS) $(GPU_LIBS)

# One recursive make brings all the GPU objects up to date (the top-level
# rules know their dependencies); the stamp is touched only when one of
# them changed, so the tests are relinked only then.
gpu-objects.stamp: FORCE
	cd $(top_builddir) && $(MAKE) $(AM_MAKEFLAGS) $(notdir $(GPU_SWIFT_OBJECTS))
	@for o in $(GPU_SWIFT_OBJECTS); do \
	  if test ! -f $@ || test "$$o" -nt $@; then touch $@ || exit 1; break; fi; \
	done

$(check_PROGRAMS): gpu-objects.stamp
endif

CLEANFILES = gpu-objects.stamp

.PHONY: FORCE
FORCE:

# GPU tests: built and run only in CUDA builds. testGpuKernel and
# testGpuHydroPairs exit with code 77 (SKIP) when the CUDA runtime reports
# no device, and 99 (hard error) on any other CUDA error.
EXTRA_DIST += gpu/testGpuKernel.c gpu/testGpuKernelDevice.cu gpu/testGpuHydroPairsDevice.cu \
              gpu/hydro_recursion.h

if HAVECUDA
TESTS += testGpuKernel testGpuHydroPairs testGpuHydroRecursion
check_PROGRAMS += testGpuKernel testGpuHydroPairs testGpuHydroRecursion

# Device code of the tests, compiled like the GPU code of SWIFT itself; the
# compilers write each object's header dependencies into a .d file.
GPU_TEST_COMPILE = $(GPUCC) -c $(GPU_CPPFLAGS) $(GPU_FLAGS) -I$(top_srcdir)/src -I$(top_builddir)

# As in the top-level Makefile, regenerate missing dependency files by
# rebuilding the corresponding object.
gpu/testGpuKernelDevice.d gpu/testGpuHydroPairsDevice.d gpu/testGpuKernelHost.d:

gpu/testGpuKernelDevice.o: $(srcdir)/gpu/testGpuKernelDevice.cu gpu/testGpuKernelDevice.d Makefile
	@$(MKDIR_P) gpu
	$(GPU_TEST_COMPILE) $(srcdir)/gpu/testGpuKernelDevice.cu -o $@ -MD -MF gpu/testGpuKernelDevice.d -MT $@

gpu/testGpuHydroPairsDevice.o: $(srcdir)/gpu/testGpuHydroPairsDevice.cu gpu/testGpuHydroPairsDevice.d Makefile
	@$(MKDIR_P) gpu
	$(GPU_TEST_COMPILE) $(srcdir)/gpu/testGpuHydroPairsDevice.cu -o $@ -MD -MF gpu/testGpuHydroPairsDevice.d -MT $@

# testGpuKernel checks that the device kernel is the same formula as the
# host kernel. The device uses strict IEEE arithmetic (-fmad=false), so the
# host side of this test is compiled and linked with strict arithmetic too:
# no CFLAGS, whose -ffast-math changes the last bits of W and dW and, at the
# link, adds crtfastmath (flush-to-zero). It needs neither libswiftsim nor
# the swift device objects (it compiles its own copy of the device kernel),
# so it replaces AM_LDFLAGS and the link command.
GPU_KERNEL_TEST_HOST_CFLAGS = -O2 -fno-fast-math -ffp-contract=off

gpu/testGpuKernelHost.o: $(srcdir)/gpu/testGpuKernel.c gpu/testGpuKernelHost.d Makefile
	@$(MKDIR_P) gpu
	$(CC) $(DEFS) $(DEFAULT_INCLUDES) $(AM_CFLAGS) $(CPPFLAGS) $(GPU_KERNEL_TEST_HOST_CFLAGS) -c $(srcdir)/gpu/testGpuKernel.c -o $@ -MD -MF gpu/testGpuKernelHost.d -MT $@

-include gpu/testGpuKernelDevice.d gpu/testGpuHydroPairsDevice.d gpu/testGpuKernelHost.d

testGpuKernel_SOURCES =
testGpuKernel_LDFLAGS = $(GPU_LDFLAGS)
testGpuKernel_LDADD = gpu/testGpuKernelHost.o gpu/testGpuKernelDevice.o $(GPU_LIBS) -lm
testGpuKernel_DEPENDENCIES = gpu/testGpuKernelHost.o gpu/testGpuKernelDevice.o
testGpuKernel_LINK = $(CCLD) $(GPU_KERNEL_TEST_HOST_CFLAGS) $(testGpuKernel_LDFLAGS) $(LDFLAGS) -o $@

# testGpuHydroPairs calls the production GPU launch functions (gpu_hydro.o)
testGpuHydroPairs_SOURCES = gpu/testGpuHydroPairs.c
testGpuHydroPairs_LDADD = gpu/testGpuHydroPairsDevice.o
testGpuHydroPairs_DEPENDENCIES = gpu/testGpuHydroPairsDevice.o

# testGpuHydroRecursion runs the host side of the GPU hydro recursion only
# (no device needed)
testGpuHydroRecursion_SOURCES = gpu/testGpuHydroRecursion.c

CLEANFILES += gpu/testGpuKernelHost.o gpu/testGpuKernelDevice.o gpu/testGpuHydroPairsDevice.o \
              gpu/testGpuKernelHost.d gpu/testGpuKernelDevice.d gpu/testGpuHydroPairsDevice.d
endif
