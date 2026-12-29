# HUMAN.EXE ML Completion Checklist (Phase 3)

- [x] v1 and v2 benchmarks independently reproduced from saved artifacts (`0.094562`, `0.094011`, `0.094377`)
- [x] `train_personalized.py` empty-list bug & file-size readiness check fixed and tested
- [x] `PersistentPersonalizationService` + Alembic config wired to SQLAlchemy repository and restart-tested
- [x] 300 genuinely distinct HBD-1 scenarios generated (`0` exact dups, `0` near-dups `>= 0.80`, max TF-IDF sim `0.2595`)
- [x] Official IPIP 50-item Big Five key verified verbatim from `ipip.ori.org/newBigFive5broadKey.htm` (`VERIFIED_OFFICIAL_IPIP_ORI_ORG`)
- [x] CPC18 (`694,500` rows, `CC BY 4.0`) downloaded, deduplicated (`2` overlaps removed), evaluated as external zero-shot OOD benchmark
- [x] Preprocessing comparison (`7` scalers) & in-fold feature selection (`Top 20..173`) executed
- [x] Mandatory learning curve (`10%..100%`, 2 seeds) executed with plot & analysis
- [x] 9 diverse algorithms trained and compared (`ElasticNet, KNN, SVR, MLP, HistGBR, ExtraTrees, XGBoost CUDA, LightGBM, CatBoost`)
- [x] Analytical-gradient SLSQP fixed (`5/5` outer nested folds converged) & strict nested 5×3 group stacking executed
- [x] Separate 5,000-rep paired grouped bootstraps computed on both Historical Test and external CPC18 OOD
- [x] `33/33` automated tests passed
- [x] Zero AI Agents, zero frontend, zero game edits, zero git commits/pushes
- [ ] Live PostgreSQL migration (`BLOCKED_BY_PERMISSION`: awaiting `HUMAN_EXE_DATABASE_URL` + `psycopg`)
- [ ] Real consented first-party HBD-1 user decisions (`AWAITING_REAL_DATA`)
- [ ] Choices13K explicit commercial license verification (`BLOCKED_BY_LICENCE`)
