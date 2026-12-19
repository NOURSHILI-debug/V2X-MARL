# SOTA comparison table (deliverable 2)

> **Note (13 Dec 2026):** until 13 Dec 2026 this file held only three rows: VDN, QMIX and MAPPO. They are replaced by the comparative table below, copied from `SOTA_table.md` (prepared 13 Dec 2026). One cell was changed after copying: the MAPPO entry in "Reproduced by us on CARLA?". The "Sources" and "To check" sections are copied from the same file; source 7 now gives the full author list.

Prepared 13 Dec 2026. Every row was checked against a source page seen during this session (abstract, publisher page or the PDF you uploaded). Where a cell comes from general knowledge and was not re-checked, it is marked **(not re-checked)**. Nothing here is a result from our own CARLA runs.

## Comparative table

| Method | Venue | Paradigm | Credit assignment | Grouping / communication | Domain evaluated in the paper | Code | Reproduced by us on CARLA? |
|---|---|---|---|---|---|---|---|
| **VDN** (Sunehag et al.) | arXiv 2017; AAMAS 2018 extended abstract | Value-based, CTDE | Team value learned as a sum of per-agent values from one team reward | None | Partially observable cooperative multi-agent domains | PyMARL / EPyMARL **(not re-checked)** | Pilot only: 1 seed, not a reproduction |
| **QMIX** (Rashid et al.) | ICML 2018, PMLR 80:4295-4304 | Value-based, CTDE | Mixing network combines per-agent values monotonically into the joint value; conditioning on global state is from the paper body **(not re-checked)** | None | StarCraft II micromanagement | PyMARL / EPyMARL **(not re-checked)** | Pilot only: 1 seed, not a reproduction |
| **MAPPO** (Yu et al.) | NeurIPS 2022, Datasets and Benchmarks track | On-policy PPO, centralised value function | Shared team value / advantage | None | Particle-world, StarCraft multi-agent, Hanabi, Google Research Football | github.com/marlbenchmark/on-policy | Not yet: implemented, 1-seed pilot only; main training planned |
| **GoMARL** (Zang et al.) | NeurIPS 2023 | Value-based with learned groups | Joint value factorised into group-wise values | Learns **dynamic groups of agents automatically** for value factorisation and hierarchical control. Grouping here serves learning and credit assignment, not choosing V2X communication partners. | StarCraft II micromanagement, Google Research Football | Not found in this session | No |
| **Trust-MARL** (Pan, Wang, Claudel, Shi) | arXiv 2506.12600, preprint (not peer-reviewed) | MARL with a trust mechanism | Not stated in the abstract | Inter-agent trust for group-level coordination; dynamic trust adjusts cooperation with human-driven and connected vehicles | Cooperative on-ramp merging in heterogeneous traffic | Not found in this session | No |
| **CoPO** (Peng et al.) | NeurIPS 2021 | Coordinated policy optimisation | Individual, neighbourhood and global value networks (supplement, Algorithm 1) | Coordination through a social-psychology-inspired factor over nearby agents; no learned communication partner choice | Five traffic environments: roundabout, bottleneck, parking lot, tollgate, intersection | github.com/decisionforce/CoPO | No |
| **SIGN-MAPPO** (Fan et al.) | arXiv 2610.15577v1 (11 Oct 2026), preprint (not peer-reviewed) | MAPPO with graph attention | Shared graph-attention policy | Each vehicle builds a **receiver-specific graph** from the peer-state records it has; intentions exchanged by timestamped V2V messages; conflict-aware arbitration; human-driver intent features | SUMO, mixed-traffic unsignalized intersection, Stop/Go decisions | Not stated in the abstract | No |

## Sources

1. Sunehag et al., "Value-Decomposition Networks For Cooperative Multi-Agent Learning", arXiv:1706.05296; AAMAS 2018 extended abstract (ifaamas.org/Proceedings/aamas2018/pdfs/p2085.pdf).
2. Rashid et al., "QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning", ICML 2018, proceedings.mlr.press/v80/rashid18a.html; arXiv:1803.11485.
3. Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games", NeurIPS 2022, arXiv:2103.01955.
4. Zang et al., "Automatic Grouping for Efficient Cooperative Multi-Agent Reinforcement Learning", NeurIPS 2023, proceedings.neurips.cc/paper_files/paper/2023/hash/906c860f1b7515a8ffec02dcdac74048-Abstract-Conference.html.
5. Pan et al., "Trust-MARL: Trust-Based Multi-Agent Reinforcement Learning Framework for Cooperative On-Ramp Merging Control in Heterogeneous Traffic Flow", arXiv:2506.12600.
6. Peng et al., "Learning to Simulate Self-Driven Particles System with Coordinated Policy Optimization", NeurIPS 2021, arXiv:2110.13827; code github.com/decisionforce/CoPO.
7. Zide Fan, Jiahui Yuan, Kaixin Zhang, Junhao Fan, Xiaohe Li, Yiru Wang, "SIGN-MAPPO: State-Intent-Aware Graph Multi-Agent Reinforcement Learning for Cooperative Driving under Imperfect V2X", arXiv:2610.15577v1 (uploaded PDF).

## To check before this goes in the report

- Code links for VDN and QMIX (PyMARL / EPyMARL). The repo's own `docs/sota_A.md` lists them; I did not re-open the repositories.
- Whether GoMARL, Trust-MARL and SIGN-MAPPO have public code.
- The QMIX detail about conditioning on the global state, in the paper body.
- Confirm with your supervisor that "GoMARL" means Zang et al. 2023.
- `docs/sota_B.md` row [4] says "GoMARL is not the paper's title or a verified canonical method name". That sentence is about a different paper ("Goal-Oriented MARL for Decentralized Agent Teams"). The name GoMARL is the method name in Zang et al. 2023, so the two must not be mixed up. Reword that row.
- Possible additions I did not verify and will not cite until checked: MACAD-Gym, CommNet, TarMAC, DGN.
