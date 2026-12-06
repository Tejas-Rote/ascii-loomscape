from engine.simulation import (
    AnalyticalIntegrator,
    EvaluatedParticle,
    FixedStepIntegrator,
    Force,
    ForceField,
    Gravity,
    Integrator,
    Particle,
    ParticleEmitter,
    ParticleSpace,
    ParticleStore,
    ParticleSystem,
    ParticleSystemState,
    SimulationEvaluator,
    Wind,
)


def test_public_simulation_api_exports_expected_types():
    exported = (
        Particle,
        ParticleEmitter,
        ParticleSpace,
        ParticleStore,
        EvaluatedParticle,
        ParticleSystemState,
        ParticleSystem,
        Force,
        ForceField,
        Gravity,
        Wind,
        Integrator,
        AnalyticalIntegrator,
        FixedStepIntegrator,
        SimulationEvaluator,
    )

    assert all(isinstance(item, type) for item in exported)


def test_public_api_can_construct_and_evaluate_a_system():
    system = ParticleSystem(
        emitter=ParticleEmitter(emission_rate=2.0, lifetime=3.0, seed=7),
        force_field=ForceField(forces=[Gravity(acceleration_vector=(0, 0, 0))]),
        integrator=AnalyticalIntegrator(),
    )

    state = system.evaluate(1.0)

    assert isinstance(state, ParticleSystemState)
    assert len(state.particles) == 3
