# Intervention Models: Research Basis, Contracts, and Limits

## Scope

The two intervention modules are research assessments, not validated maintenance predictors. They do not calculate SOH restoration, degradation benefit, safety approval, or a maintenance recommendation. The baseline SOH projection is experimental and is reported separately. Eligibility is `unknown` unless a documented production rule supports a conclusion; the current production rule registry does not contain rules for these interventions.

## Maintenance A: BTMS thermal-management optimization

The model compares two temperature trajectories from the same supplied initial condition using a one-node lumped energy balance:

`C_th * dT/dt = Q_gen - Q_cool`

For constant terms over duration `t`, the implementation calculates `T_final = T_initial + (Q_gen - Q_cool) * t / C_th`. Baseline and intervention trajectories use their respective supplied heat-removal rates. It reports temperatures in kelvin, duration in seconds, heat rates in watts, and thermal capacity in joules per kelvin. Input temperature may be kelvin or degrees Celsius and is normalized to kelvin.

The required values are initial temperature, thermal capacity, heat generation, baseline heat removed, intervention heat removed, and duration. The XJTU aggregate feature workbook does not provide these quantities as a coherent, battery-specific thermal time series. Heat capacity may be derived only from documented mass and material-specific heat-capacity measurements for the represented thermal body. Temperatures, heat generation, cooling rates, and duration require measurements or explicit experimental assumptions. Any parameter fitting requires thermal calibration data; the current model is marked uncalibrated and uncertainty is not quantified.

The uniform-temperature, constant-rate, single-lump assumptions omit spatial gradients, pack geometry, transient controls, and electrochemical coupling. A calculated temperature difference is not proof of BTMS effectiveness or lower degradation.

## Maintenance B: battery-aware adaptive charging optimization

The model describes supplied baseline and intervention charge traces. Each trace requires at least two strictly time-ordered samples containing elapsed time (s), current (A), voltage (V), temperature (K or degC), and SOC (fraction from 0 to 1). Samples must have provenance and belong to the same battery as the registered Twin. It calculates charge throughput by trapezoidal integration of current over time, energy by trapezoidal integration of `I * V` over time, maximum current, observed ranges, and C-rate as maximum current divided by rated capacity in Ah when that capacity is supplied.

Aggregate summaries cannot substitute for complete traces because they do not preserve aligned current, voltage, temperature, SOC, and timestamps needed to integrate charge/energy or check limits over the observed profile. No trace is synthesized from summary features.

Constraint comparisons require battery-specific values with matching units and verified provenance from manufacturer documentation or a BMS record. Supported constraints are maximum current (A), maximum voltage (V), minimum/maximum temperature (K), and maximum SOC (fraction). Missing constraints remain unknown; no generic universal limit is assumed. The trace summary is descriptive and does not estimate degradation or safety.

## Provenance and verification

Every supplied scalar or charging sample carries `source_class`, `source_id`, `verification_status`, and `battery_id`; an optional timestamp can be included. Supported source classes include `dataset_measured`, `external_measured`, `cnn_prediction`, `manually_supplied`, `synthetic_demo`, `experimental_assumption`, `manufacturer_documentation`, and `bms_record`. Provenance does not itself prove measurement quality. The backend rejects evidence for another battery or a stale snapshot version. Synthetic or experimental inputs require explicit sensitivity mode and cannot establish production eligibility.

The shared result envelope contains intervention ID/name/purpose, `model_version`, battery and snapshot identity, eligibility, separate baseline/intervention outcomes, degradation impact (currently null), calibration and uncertainty status, data classification, inputs, missing inputs, explanations, assumptions, limitations, research references, and constraint violations. Missing values remain absent/null and are not replaced with zero. Current model versions are `btms-lumped-v1` and `adaptive-charge-profile-v1`; both are uncalibrated and report uncertainty as not quantified.

## API routes

- `POST /api/interventions/assess`: accepts `battery_id`, optional `additional_cycles`, and optional `intervention_evidence`. Evidence carries the matching `battery_id` and registered `snapshot_version`, with optional `thermal` and `charging` objects. The exact typed parsers and FastAPI OpenAPI schema are authoritative (`/docs`).
- `POST /api/agent/decide`: runs the goal-directed assessment and persists its decision. Optional `intervention_evidence` uses the same contract. The response includes the experimental baseline and independent intervention assessments; a recommendation is not inferred from thermal or charging descriptors.
- `POST /api/agent/demo-decide`: separate illustrative demo. Synthetic evidence and definitions are server-owned, client-supplied evidence is rejected, and demo decisions are not production decision-history records.
- `GET /api/agent/batteries/{battery_id}/decisions` and decision detail: persisted new decisions and older records remain readable. Legacy scenario records are illustrative/experimental and are not reinterpreted as validated intervention outcomes.

The Twin is read through one captured registered snapshot per assessment. Evidence identity and version are checked against it. The assessment does not mutate Twin state.

## Research references and what they support

1. Rajib Mahamud and Chanwoo Park (2022), “Theory and Practices of Li-Ion Battery Thermal Management for Electric and Hybrid Electric Vehicles,” *Energies*, 15(11), 3930. [doi:10.3390/en15113930](https://doi.org/10.3390/en15113930). This review discusses lumped-capacitance and other thermal model classes and energy balances. It supports the form of a simplified thermal balance, not this software's parameter values or any intervention result.
2. Gints Kučinskis, Maral Bozorgchenani, Max Feinauer, Michael Kasper, Margret Wohlfahrt-Mehrens, and Thomas Waldmann (2022), “Arrhenius plots for Li-ion battery ageing as a function of temperature, C-rate, and ageing state – An experimental study,” *Journal of Power Sources*, 549, 232129. [doi:10.1016/j.jpowsour.2022.232129](https://doi.org/10.1016/j.jpowsour.2022.232129). This experimental work demonstrates chemistry-, C-rate-, temperature-, and ageing-dependent effects; it motivates the need for scoped calibration and does not calibrate the implemented lumped model.
3. Manuel Weiss et al. (2021), “Fast Charging of Lithium-Ion Batteries: A Review of Materials Aspects,” *Advanced Energy Materials*, 11(33), 2101126. [doi:10.1002/aenm.202101126](https://doi.org/10.1002/aenm.202101126). This review discusses material and transport limitations of fast charging. It supports the need for battery-specific charging context, not a universal threshold or a degradation score in this implementation.
4. Zhenhai Gao, Haicheng Xie, Xianbin Yang, Wanfa Niu, Shen Li, and Siyan Chen (2022), “The Dilemma of C-Rate and Cycle Life for Lithium-Ion Batteries under Low Temperature Fast Charging,” *Batteries*, 8(11), 234. [doi:10.3390/batteries8110234](https://doi.org/10.3390/batteries8110234). This study supports that C-rate and temperature can interact with ageing outcomes under the studied conditions. It does not validate a result for an uncharacterized battery.

The implemented equations are elementary lumped energy balance and numerical trace integration. These references provide scientific context; they do not establish that the intervention models are calibrated or validated maintenance-effect models.

## Calibration and validation needed

Before using either model to make effectiveness claims, gather battery- and pack-specific thermal or charging measurements, define the intended operating domain and documented constraints, estimate parameters on calibration data, quantify uncertainty, and evaluate predictions against independent held-out experiments. A degradation claim would additionally require a validated chemistry- and mechanism-appropriate ageing model and intervention outcome data. Until those requirements are met, do not report SOH improvement or maintenance effectiveness.
