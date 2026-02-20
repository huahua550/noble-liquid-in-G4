#include "EsliquidModel.hh"
#include <utility>
#include <map>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#include <tuple>

#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include "G4EmParameters.hh"
#include "G4ParticleChangeForMSC.hh"
#include "G4ParticleDefinition.hh"
#include "G4RandomDirection.hh"
#include "G4NistManager.hh"
#include "G4ios.hh"
#include "G4VDiscreteProcess.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4Material.hh"
#include "G4DynamicParticle.hh"
#include "Randomize.hh"

/**
 * Constructor: Initializes the model and loads external cross-section data.
 */
EsliquidModel::EsliquidModel(const G4String &processName)
    : G4VDiscreteProcess(processName)
{
    initialize_crosssection_data();
}

EsliquidModel::~EsliquidModel() {}

/**
 * Loads energy and momentum transfer cross-section data for Noble Liquids (Ne, Ar, Kr, Xe)
 * from external text files. Data is stored in internal maps.
 */
void EsliquidModel::initialize_crosssection_data()
{
    const char *filenames[] = {
        "../datawithcore/Lne-energytransfer.txt",
        "../datawithcore/Lne-momentumtransfer.txt",
        "../datawithcore/Lar-energytransfer.txt",
        "../datawithcore/Lar-momentumtransfer.txt",
        "../datawithcore/Lkr-energytransfer.txt",
        "../datawithcore/Lkr-momentumtransfer.txt",
        "../datawithcore/Lxe-energytransfer.txt",
        "../datawithcore/Lxe-momentumtransfer.txt",
    };
    const G4String elements[] = {"ne", "ar", "kr", "xe"};
    size_t numElements = sizeof(elements) / sizeof(elements[0]);
    size_t numFiles = sizeof(filenames) / sizeof(filenames[0]);

    for (size_t i = 0; i < numElements; ++i)
    {
        std::vector<G4double> energy_values_vector;
        std::vector<G4double> momentum_values_vector;
        for (size_t j = 0; j < 2; j++) // Process energy and momentum files for each element
        {
            std::ifstream file(filenames[j + i * 2]);
            std::string line;
            if (std::getline(file, line))
            {
                std::istringstream iss(line);
                std::string value;
                while (getline(iss, value, ','))
                {
                    G4double val = std::stod(value);
                    if (j == 0) energy_values_vector.push_back(val);
                    else momentum_values_vector.push_back(val);
                }
            }
            file.close();
        }
        crosssection_e_table[elements[i]] = energy_values_vector;
        crosssection_m_table[elements[i]] = momentum_values_vector;
    }
}

/**
 * Maps kinetic energy to the corresponding data index using a logarithmic scale.
 */
G4int EsliquidModel::index(G4double kinEnergy, G4double epsmin, G4double epsmax, int eV_number)
{
    if (kinEnergy < epsmin) kinEnergy = epsmin;
    
    int ind = static_cast<int>(std::round((eV_number - 1) / log10(epsmax / epsmin) * log10(kinEnergy / epsmin)));
    
    if (ind >= 1000) ind = 999;
    if (ind < 1) ind = 1;
    return ind;
}

/**
 * Retrieves the energy-transfer (xsec_el_e) and momentum-transfer (xsec_el_m) 
 * cross-sections based on the current particle energy and material Z.
 */
std::pair<G4double, G4double> EsliquidModel::get_crosssection_data(G4double kinEnergy, G4double atomicNumber)
{
    G4String atomName;
    G4double xsec_el_e = 0;
    G4double xsec_el_m = 0;

    switch (static_cast<int>(atomicNumber))
    {
        case 10: atomName = "ne"; break;
        case 18: atomName = "ar"; break;
        case 36: atomName = "kr"; break;
        case 54: atomName = "xe"; break;
        default: G4cerr << "Atomic number " << atomicNumber << " not supported." << G4endl; return {0,0};
    }

    static const G4double epsmin = 1.e-4, epsmax = 10; // Energy range in eV
    G4int idx = index(kinEnergy, epsmin, epsmax, 1000);

    if (crosssection_e_table.count(atomName)) xsec_el_e = crosssection_e_table[atomName][idx];
    if (crosssection_m_table.count(atomName)) xsec_el_m = crosssection_m_table[atomName][idx];

    return std::make_pair(xsec_el_e, xsec_el_m);
}

/**
 * Calculates the Mean Free Path (lambda) based on the total cross-section and material density.
 */
G4double EsliquidModel::get_PathLength(G4double xsec_el_e, G4double xsec_el_m, G4Material *material, const G4DynamicParticle *dp)
{
    G4double atomicDensity = material->GetTotNbOfAtomsPerVolume() * 1000; 
    G4double K_var = (xsec_el_e + xsec_el_m) * 1e-4; // Effective cross-section factor
    G4double lambda = 1.0 / (atomicDensity * 1e6 * K_var); // MFP in meters
    return lambda * m;
}

G4double EsliquidModel::GetMeanFreePath(const G4Track &track, G4double, G4ForceCondition *)
{
    const G4DynamicParticle* dp = track.GetDynamicParticle();
    G4Material* material = track.GetMaterial();
    G4double kinEnergy = dp->GetKineticEnergy();

    auto crossSections = get_crosssection_data(kinEnergy * 1E6, material->GetZ());
    return get_PathLength(crossSections.first, crossSections.second, material, dp);
}

G4double EsliquidModel::PostStepGetPhysicalInteractionLength(const G4Track &track, G4double previousStepSize, G4ForceCondition *condition)
{
    return GetMeanFreePath(track, previousStepSize, condition);
}

/**
 * Physics Kernel: Computes the new direction and energy after an elastic scattering event.
 * Transforms between Laboratory and Center-of-Mass frames (assuming atom initially at rest).
 */
std::tuple<G4ThreeVector, G4ThreeVector, G4double> EsliquidModel::elastic_scattering(
    const G4DynamicParticle *dp, G4Material *material, double xsec_el_e, double xsec_el_m)
{
    G4ThreeVector momentum = dp->GetMomentum();
    G4double electron_mass = dp->GetDefinition()->GetPDGMass();
    G4double electron_mass_kg = 9.10956e-31;
    G4double electron_totenergy = std::sqrt(momentum.mag2() + electron_mass * electron_mass);
    
    G4ThreeVector velocity_c = momentum / electron_totenergy;
    G4ThreeVector origin_v = velocity_c * CLHEP::c_light * 1e6; // m/s

    // Calculate effective atomic mass of the material
    G4double avgAtomicMass = 0.0;
    const G4ElementVector *elements = material->GetElementVector();
    const G4double *atomFractions = material->GetFractionVector();
    for (size_t i = 0; i < elements->size(); ++i)
    {
        avgAtomicMass += atomFractions[i] * (*elements)[i]->GetA();
    }
    G4double atom_mass = avgAtomicMass * 1.660539066e-27; // kg

    // Kinematics: Center of Mass (CM) transformation
    G4ThreeVector unit_vec = G4RandomDirection();
    G4ThreeVector atomVelocity(0, 0, 0); // Assuming cold liquid (stationary atoms)
    G4ThreeVector V_cm = (electron_mass_kg * origin_v + atom_mass * atomVelocity) / (electron_mass_kg + atom_mass);
    G4ThreeVector v_e_cm = origin_v - V_cm;
    G4double v_e_cm_mag = v_e_cm.mag();

    // In CM frame, speed is conserved, direction is randomized
    G4ThreeVector v_e_cm_after = v_e_cm_mag * unit_vec;
    G4ThreeVector v1 = V_cm + v_e_cm_after; // Back to Lab frame

    // Stochastic selection between energy and momentum transfer weighting
    double norm_v1 = v1.mag();
    double norm_v2 = origin_v.mag();
    double r = xsec_el_m / xsec_el_e;
    G4double randomNumber = G4UniformRand();
    G4ThreeVector v;

    if (xsec_el_m < xsec_el_e)
    {
        v = (randomNumber > r) ? (norm_v1 / norm_v2 * origin_v) : v1;
    }
    else
    {
        v = (randomNumber < (1.0 / r)) ? v1 : (norm_v2 / norm_v1 * v1);
    }

    G4ThreeVector newDirection = v.unit();
    G4double newEnergy = 0.5 * electron_mass * v.mag2() / (CLHEP::c_light * 1e6 * CLHEP::c_light); // eV

    return std::make_tuple(newDirection, v, newEnergy);
}

/**
 * Updates the particle state (Energy, Momentum, Velocity) after the interaction occurs.
 */
G4VParticleChange *EsliquidModel::PostStepDoIt(const G4Track &track, const G4Step &step)
{
    aParticleChange.Initialize(track);
    const G4DynamicParticle *dp = track.GetDynamicParticle();
    G4Material *material = track.GetMaterial();
    G4double kinEnergy = dp->GetKineticEnergy();

    auto crossSections = get_crosssection_data(kinEnergy * 1E6, material->GetZ());
    auto change = elastic_scattering(dp, material, crossSections.first, crossSections.second);

    G4ThreeVector newDirection = std::get<0>(change);
    G4ThreeVector newVelocity = std::get<1>(change);
    G4double newEnergy = std::get<2>(change);

    aParticleChange.ProposeMomentumDirection(newDirection);
    aParticleChange.ProposeEnergy(newEnergy * eV);
    aParticleChange.ProposeVelocity(newVelocity.mag() * m / s);

    return &aParticleChange;
}

G4VParticleChange *EsliquidModel::AlongStepDoIt(const G4Track &track, const G4Step &)
{
    aParticleChange.Initialize(track);
    return &aParticleChange;
}