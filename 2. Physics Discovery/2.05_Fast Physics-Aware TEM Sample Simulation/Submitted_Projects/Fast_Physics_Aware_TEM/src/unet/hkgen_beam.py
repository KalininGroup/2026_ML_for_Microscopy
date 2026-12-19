"""Development: the physics generator with its crystal amplitudes from BeamNet."""
import hkgen
import nncrystal
hkgen.TEXTURE = "procedural"
nncrystal.use()
generate = hkgen.generate
