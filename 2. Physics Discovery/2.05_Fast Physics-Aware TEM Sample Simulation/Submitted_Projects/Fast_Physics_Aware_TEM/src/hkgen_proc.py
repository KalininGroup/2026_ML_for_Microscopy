"""hkgen with the amorphous texture generated from the specimen seed instead of taken from the mesoscale wave."""
import hkgen
hkgen.TEXTURE = "procedural"
generate = hkgen.generate
