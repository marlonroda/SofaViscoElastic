cmake_minimum_required(VERSION 3.12)
project(SofaViscoElastic VERSION 1.0)


set(SOFAVISCOELASTIC_SOURCE_DIR src/SofaViscoElastic)

set(HEADER_FILES
    ${SOFAVISCOELASTIC_SOURCE_DIR}/config.h.in
    ${SOFAVISCOELASTIC_SOURCE_DIR}/init.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoelasticityFEMDrawing.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoelasticityFEMForceField.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoelasticityFEMForceField.inl
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoHyperelasticityFEMForceField.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoHyperelasticityFEMForceField.inl

    ## VISCOELASTIC MATERIALS
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/BaseViscoelasticMaterial.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/MaxwellFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/MaxwellSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/SLSMaxwellSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/KelvinVoigtFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/KelvinVoigtSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/SLSKelvinVoigtSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/SLSKelvinVoigtFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/SLSMaxwellFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/Burgers.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscoelastic/LinearElastic.h

    ## VISCOHYPERELASTIC MATERIALS 
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/BaseViscoHyperelasticMaterial.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSNeoHookeanFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSNeoHookeanSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSStableNeoHookeanFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSStableNeoHookeanSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSMooneyRivlinFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSMooneyRivlinSecondOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSOgdenFirstOrder.h
    ${SOFAVISCOELASTIC_SOURCE_DIR}/material/viscohyperelastic/SLSOgdenSecondOrder.h


)

set(SOURCE_FILES
    ${SOFAVISCOELASTIC_SOURCE_DIR}/init.cpp
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoelasticityFEMForceField.cpp
    ${SOFAVISCOELASTIC_SOURCE_DIR}/TetrahedronViscoHyperelasticityFEMForceField.cpp

    )

find_package(Sofa.Simulation.Core REQUIRED)

sofa_find_package(SofaPython3 QUIET)

# CUDA support for SofaViscoElastic
find_package(CUDAToolkit QUIET)
find_package(SofaCUDA QUIET)

if(SofaCUDA_FOUND AND CUDAToolkit_FOUND)
    # same default as SofaCUDA.Core; must be set before the CUDA language is enabled
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
            set(CMAKE_CUDA_ARCHITECTURES native)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 75)
        endif()
    endif()
    enable_language(CUDA)
    message(STATUS "[SofaViscoElastic] Found SofaCUDA and CUDAToolkit - Enabling CUDA Viscoelastic Force Fields")
    list(APPEND HEADER_FILES
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/CudaTetrahedronViscoelasticityFEMForceField.h
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/CudaViscoelasticityElementStiffness.h
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerMath.h
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerKernelBody.h
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerTetrahedronFEMForceField.h
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerTetrahedronFEMForceField.inl
    )
    list(APPEND SOURCE_FILES
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/CudaTetrahedronViscoelasticityFEMForceField.cpp
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/CudaTetrahedronViscoelasticityFEMForceField.cu
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerTetrahedronFEMForceField.cpp
        ${SOFAVISCOELASTIC_SOURCE_DIR}/cuda/ZenerTetrahedronFEMForceField.cu
    )
endif()

add_library(${PROJECT_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES})
target_link_libraries(${PROJECT_NAME} PUBLIC Sofa.Simulation.Core)

if(SofaCUDA_FOUND AND CUDAToolkit_FOUND)
    target_link_libraries(${PROJECT_NAME} PUBLIC SofaCUDA CUDA::cudart)
    target_compile_definitions(${PROJECT_NAME} PRIVATE SOFAVISCOELASTIC_HAVE_CUDA)
    target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/SofaViscoElastic/cuda)
endif()


sofa_create_package_with_targets(
    PACKAGE_NAME ${PROJECT_NAME}
    PACKAGE_VERSION ${Sofa_VERSION}
    TARGETS ${PROJECT_NAME} AUTO_SET_TARGET_PROPERTIES
    INCLUDE_SOURCE_DIR "src"
    INCLUDE_INSTALL_DIR "${PROJECT_NAME}"
     RELOCATABLE "plugins"
)

if(SofaPython3_FOUND)
    add_subdirectory(Bindings)
endif()
