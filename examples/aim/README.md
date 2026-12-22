# ChronusQ + AIM 1.1.0 Showcase Examples

Runnable reference decks exercising all five qualification pillars across `.wfx` (`AIM-WFX-3.0`), `.aimh5`, and the in-process `CHRONUSQ_AIM_DIRECT` bridge:

| Pillar | Deck | What it demonstrates |
| --- | --- | --- |
| 1 | `01_h2o_1c_casscf_bie.inp` | Water 1c SA-CASSCF(2,2)/6-31G(d) natural orbitals, mirror planes, lone-pair concentration candidates, IAS, and BIE closure. |
| 2a | `02a_h2o_4c_dcb_dhf.inp` | Compact water finite-Gaussian 4C-DCB DHF/STO-3G (exact geometry of AIM's `h2o.wfx`), source of `share/aim/examples/h2o_4c_dcb.wfx`. |
| 2b | `02b_h2o_4c_dcb_casci.inp` | Water finite-Gaussian 4C-DCB CASCI(2,4)/STO-3G: state-bound correlated 4C-DCB metadata, full-space spinor pair reconstruction, honest `--bie auto` refusal (`field_pair_density_unsupported`) with molecular 4c audit, and explicit `--bie on --bie-partition topological_component_sum`. |
| 3a | `03a_hdp_neoss.inp` | `HD+` at 2.0 bohr `NEOSS` (mean-field multicomponent SCF). |
| 3b | `03b_hdp_neo_fci.inp` | `HD+` at 2.0 bohr 2c `NEO-FCI` (correlated multicomponent CASCI with species natural orbitals; 2c cross-species `e-a` 2-RDM honestly withheld). |
| 3c | `03c_hcn_neo_casci.inp` | `HCN` 1c `NEO-CASCI(4,4)` + quantum proton `(1,4)` (`cc-pVDZ`/`prot-sp`): species natural orbitals and full-orbital cross-species `e-a` 2-RDM passing `aim_mc_validate_ea_2rdm`. |
| 4 | `04_h2o_rt_tdhf.inp` | Laser-driven water `RT-TDHF/6-31G(d)` (`rt_frames`) with non-stationary BIE refusal. |
| 5a–5d | `05a_*` .. `05d_*` | Honest refusal controls: `KS-DFT` (`RB3LYP`), dynamic-all Cholesky `RI`, `2C-X2C` (`ALH`), and `U91+` p-only shell (`no_isolated_attractor`). |

Run all decks with:

```sh
sh examples/aim/run_aim_showcase.sh build-1.1.0/chronusq /path/to/aim /path/to/out 0
```

Pass `1` as the fourth argument to enable the in-process `CHRONUSQ_AIM_DIRECT` bridge (requires `CQ_ENABLE_AIM_DIRECT=ON`). Set `CHRONUSQ_AIM_DIRECT_BIE=off` (topology/populations only), `on` (require canonical BIE), or `auto` (default: compute canonical BIE when supported, record `bie_status="unavailable"` otherwise).

### Relativistic, Multicomponent, & Real-Time Reporting

Every benchmark and published showcase card follows the 4-part AIM reporting discipline:

1. **3D space vs. 4D spacetime critical points:** `(n, b, r, c)` spatial signatures vs. stationary `rank4 = 3` worldline ridges and driven/coherent `rank4 = 4, sig4 = -2` spacetime events (`04_h2o_rt_tdhf`).
2. **Joint-manifold and mass-conormal zero-flux integrations** ($\sum_A N_A^{\mathrm{joint}} = 1$ for multicomponent `NEO` states `03a`–`03c`).
3. **Classical comparator line** $\mathcal{C}_{\mathrm{cl}}(R_{\mathrm{cl}})$ slice observables alongside Born–Oppenheimer nuclei.
4. **Explicit expectation-value definitions:** full joint $\langle \hat{O} \rangle_\Psi$ (with Jensen inequality $\langle 1/R \rangle_\Psi > 1/\langle R \rangle_\Psi$), comparator-line conditional, 3D one-body marginal, or 4D worldtube action.

Live showcase cards and ChronusQ test-inventory coverage are tracked at:

- <https://ftp.ericcbrown.com/pub/aim/zoo/rolling/#chronusq>
- <https://ftp.ericcbrown.com/pub/aim/zoo/rolling/test-inventory/>
