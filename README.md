# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Unknown77777777777/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Unknown77777777777/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Solver nonogram deterministik dalam satu file `main.ts` (plain JavaScript, Node 22).
Membaca puzzle dari `/input/<id>/puzzle.txt` dan menulis solusi ke
`/output/<id>/solution.txt`.

Pendekatan: belief propagation antar faktor baris/kolom (pesan dihitung dengan
DP berbobot atas penempatan blok), decimation bertahap sel paling yakin yang
diselingi propagasi line-solver eksak (DP reachability + counting), lalu
endgame DFS backtracking, local search min-conflicts, dan repair
large-neighbourhood untuk kandidat yang belum sempurna. Beberapa attempt
dengan parameter berbeda dijalankan bergiliran dalam budget unit kerja
deterministik (tanpa clock, env, atau random tak-terkontrol), sehingga output
byte-identik antar-run dan selalu berformat benar.
