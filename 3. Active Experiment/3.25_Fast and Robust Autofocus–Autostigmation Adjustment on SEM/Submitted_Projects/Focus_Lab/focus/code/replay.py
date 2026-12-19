

class Exit(Exception):pass

def encode(path):
    return bytes((z+2)*25+(x+2)*5+(y+2) for z,x,y in path).hex()

def decode(text):
    return [(v//25-2,v//5%5-2,v%5-2) for v in bytes.fromhex(text)]
