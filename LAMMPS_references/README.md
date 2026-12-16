# LAMMPS references

`aTiAl`, `stacked_Ti64`, `Conf`: original files copied from free-energy-surrogate.zip. `repeated_FL_switching`: 18 original decks, byte-identical to the corresponding raw archive decks. `portable_repeated_FL`: copies changing only read_restart and pair_coeff paths to command-line variables. No LAMMPS executable was available for testing. Original restart and MEAM files must be supplied by the author; the 500 K data files are not substitutes for 300/700 K restart states.

Run from a separate working directory with absolute paths, for example for 300 K, 200 ps, replica 1:

```sh
lmp -in /path/to/portable_repeated_FL/data300K/switch_0200ps_rep_01/in.fl \
 -var RST /path/to/300K/restart.400000.equil \
 -var LIB /path/to/library_Ti6Al4V.meam -var POT /path/to/TiAlV.meam \
 -var TEMP 300 -var KTI 0.0308 -var KAL 0.1586 -var KV 0.0583 \
 -var EQ 200000 -var SW 200000 -var SEEDV 672341 -var SEEDL 680260
```

Use repeat_parameters.csv for the remaining conditions. Requires MEAM and ti/spring support. Check original software version, potential redistribution permissions and restart compatibility. The 300 K raw manifest contains stale 700 K metadata; temperatures and seeds are taken from per-run metadata, springs from the recorded temperature-specific protocol. Original surrogate decks retain their historical relative paths. No new structures were synthesized.
