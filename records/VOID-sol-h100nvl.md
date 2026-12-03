# VOID: sol arm on an H100 NVL, 2026-11-29

Arm sol (Codex, gpt-6.2-sol, high effort) was started on community pod 5ndh9rioovjxkp, an H100 NVL ($2.59/h).
The FrontierRSI tasks accept only the H100 SXM: their environment checks require the device name
"NVIDIA H100 80GB HBM3". On the NVL both the player's timing tool and the grader refused to run.

Void, kept for the record only, never to be compared with anything:
- passes/pass-00: Fable's build. It passed its gate, but its smokes never timed anything on this GPU. Never approved.
- controls/<task>/t1: Codex ran 34 min; the official timer rejected the GPU; the grader wrote no reward
  ("Trusted environment probe failed" / "Unsupported GPU or software environment").

The pod was deleted on the owner's word (2026-11-29). The arm restarts from pass 00 on a community H100 SXM.
Contents: arms-sol/ (records as pulled), review/ (root-only review tree as backed up), pod-sol.env (dead pod).
