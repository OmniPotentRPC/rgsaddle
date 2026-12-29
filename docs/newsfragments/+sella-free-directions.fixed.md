Sella minimum and saddle searches no longer depend on a slight turn of the molecule out of the coordinate axes.
`SellaGeom::ufree` could make a free direction out of rounding, and that direction could be a turn or a shift of the whole molecule.
A minimum search then turned the molecule, took more steps, or did not finish.
