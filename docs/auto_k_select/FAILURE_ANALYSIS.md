# F-24 Per-Cluster Space Assignment & Failure Mode Analysis (192-Frame CSD)

- **House `diningroom2kitchen` (192f, Auto-K*=3):** `Joint 64.07 cm -> Ours 8.51 cm` (7.53x, `7.67 s`, `7.29 GB` vs `9.67 GB`).
  - `C1` (59f, `6.6 cm`): Dining entrance arch + narrow bookshelf corridor.
  - `C2` (57f, `7.5 cm`): Kitchen counter & cabinets.
  - `C3` (76f, `7.3 cm`): Bookshelf doorway transition + kitchen table area.
- **Flat `study2sittingroom` (192f, Auto-K*=4):** White hallway (`C4`, 45f, `12.8 cm`) and study desk (`C1`, 43f, `3.1 cm`) cleanly separate. However, `C2` (65f, `137.5 cm`) suffers **cross-room perceptual aliasing**: visually identical brown leather chairs/sofas + red Persian rugs in both the Study (`t=30..78`) and Sitting Room (`t=141..191`) are merged into one cluster without geometric verification.
- **Priory `dining2guest` (192f, Auto-K*=4):** Staircase (`C3`, 34f, `40.8 cm`), 1F dining (`C1`, 58f, `8.9 cm`), and 2F guest bedroom (`C4`, 54f, `5.9 cm`) cleanly separate. However, `C2` (46f, `249.0 cm`) merges bright-window/white-wall views from 1F (`t=0..88`) and 2F (`t=153..166`) via perceptual aliasing. (At `K=2 + F-23 Affinity Cleanup`, `C2` does not form and global ATE improves to `34.67 cm` vs `Joint 88.67 cm`.)
