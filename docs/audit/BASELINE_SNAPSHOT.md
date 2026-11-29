# Baseline Snapshot - 2026-11-29 11:21


## git_status
```
## main...origin/main
?? docs/BRANCH_HANDOFF_FEAT_TEAMMATE_SELECTION.md
?? docs/REPO_STATUS_AUDIT.md
?? docs/audit/diff_stat.txt
?? docs/audit/git_branches.txt
?? docs/audit/git_ignored.txt
?? docs/audit/git_log.txt
?? docs/audit/git_status.txt
?? docs/audit/pip_freeze.txt
?? docs/audit/uncommitted.patch
?? docs/audit/untracked_backup.zip
```

## git_log
```
c3c98f0 (HEAD -> main, origin/main, origin/HEAD, backup/pre-kickoff-20261129) Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway
906c8f2 Merge pull request #7 from NOURSHILI-debug/feat/teammate-selection
80ec255 (origin/feat/teammate-selection, feat/teammate-selection) docs: preserve CARLA validation evidence and branch handoff
f56d02b (origin/feat/scenario-h1-dense-highway) docs: finalize scenario progress
34ea173 docs: add H1 evaluation report
280c96f docs: add H1 test report
3136295 docs: add H1 implementation log
4829d98 docs: add H1 scenario design
```

## git_branches
```
  Qmix                                          42889f7 [origin/Qmix] add QMIX training, Highway demo, and CARLA integration guide
  backup/pre-kickoff-20261129                   c3c98f0 Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway
  feat/env-and-vdn                              8132f06 [origin/feat/env-and-vdn] test_env: use info['steps']
  feat/phase1-core                              e044753 [origin/feat/phase1-core] fix(carla): reward integration init, comfort terms from shared helper
  feat/teammate-selection                       80ec255 [origin/feat/teammate-selection] docs: preserve CARLA validation evidence and branch handoff
* main                                          c3c98f0 [origin/main] Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway
  test/qmix-on-carla                            d7d14b6 [origin/test/qmix-on-carla] test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed
  remotes/origin/HEAD                           -> origin/main
  remotes/origin/Qmix                           42889f7 add QMIX training, Highway demo, and CARLA integration guide
  remotes/origin/feat/env-and-vdn               8132f06 test_env: use info['steps']
  remotes/origin/feat/highway-adapter-56d       815175c docs(highway): document contract adapter layout
  remotes/origin/feat/highway-contract          1ac9985 feat(reward): align calculator with contract v1 defaults
  remotes/origin/feat/phase1-core               e044753 fix(carla): reward integration init, comfort terms from shared helper
  remotes/origin/feat/scenario-h1-dense-highway f56d02b docs: finalize scenario progress
  remotes/origin/feat/scenario-suite            cc67970 feat: scenario Stage 2 oracle fix, generic controller, density changes
  remotes/origin/feat/teammate-selection        80ec255 docs: preserve CARLA validation evidence and branch handoff
  remotes/origin/feat/v2x-channel               d4b5674 docs: V2X channel
  remotes/origin/main                           c3c98f0 Merge pull request #8 from NOURSHILI-debug/feat/scenario-h1-dense-highway
  remotes/origin/test/qmix-on-carla             d7d14b6 test: QMIX CARLA interface check (56-D obs, 24-D state, masks) - interface only, no learning claimed
```

## diff_stat
```
```

## empty_files
```
C:\Users\souro\Desktop\V2X-MARL\configs\env.yaml
C:\Users\souro\Desktop\V2X-MARL\configs\eval.yaml
C:\Users\souro\Desktop\V2X-MARL\configs\train.yaml
C:\Users\souro\Desktop\V2X-MARL\envs\__init__.py
C:\Users\souro\Desktop\V2X-MARL\marl\__init__.py
C:\Users\souro\Desktop\V2X-MARL\scripts\evaluate.py
C:\Users\souro\Desktop\V2X-MARL\scripts\make_report.py
C:\Users\souro\Desktop\V2X-MARL\scripts\train.py
```

## smoke_log
```
python.exe : C:\Users\souro\Desktop\V2X-MARL\scripts\smoke_connect.py:30: 
DeprecationWarning: datetime.datetime.utcnow() is deprecated and scheduled for 
removal in a future version. Use timezone-aware objects to represent datetimes in 
UTC: datetime.datetime.now(datetime.UTC).
At line:1 char:1
+ & $py scripts\smoke_connect.py *>&1 | Tee-Object docs\audit\smoke_log ...
+ ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (C:\Users\souro\...(datetime.UTC).:String 
   ) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 
  "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
client f06817e84 | server f06817e84
map Carla/Maps/Town10HD_Opt
traffic manager 8000 OK
spawned: True
tick 3756
tick 3757
vehicles before/after: 0 0 OK
manifest written
INFO:  Found the required file in cache!  Carla/Maps/Nav/Town10HD_Opt.bin 
INFO:  Found the required file in cache!  Carla/Maps/TM/Town10HD_Opt.bin 
```
