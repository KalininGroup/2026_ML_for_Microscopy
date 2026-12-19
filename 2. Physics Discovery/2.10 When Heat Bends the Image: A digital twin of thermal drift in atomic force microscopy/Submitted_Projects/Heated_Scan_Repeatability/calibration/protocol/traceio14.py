"""Consume only an archive range pinned to validated membership records."""
from pathlib import Path as P
import io,hashlib,csv,struct,zlib,json
from binascii import crc32
def sha(a):return hashlib.sha256(a).hexdigest()
def curves(phase,expected):
    assert phase in ('setup','test')
    data=P('../measured/metrology/'+phase+'.bin').read_bytes()
    assert sha(data)==expected
    info=P('index.csv').read_bytes()
    assert sha(info)=='3abd1765cc60c6b1e4824151d80d80281e7b3a2f62dbd4d5afa325a3283c7f23'
    entries=[r for r in csv.DictReader(io.StringIO(info.decode()))if r['member'].startswith('100_Zenodo/10_Calibrations/Calibration ')]
    assert len(entries)==50
    first,stop,beg=(0,10,98)if phase=='setup'else(10,50,280852)
    offset=0
    for i in range(first,stop):
        row=entries[i]
        assert int(row['local_header_offset'])-beg==offset
        magic,ver,flags,method,t,d,c,m,n,s,e=struct.unpack_from('<4s5H3L2H',data,offset)
        assert magic==b'PK\x03\x04' and flags==0 and method==8 and e==0
        assert c==int(row['crc32'],16) and m==int(row['compressed_bytes']) and n==int(row['uncompressed_bytes'])==167352
        assert data[offset+30:offset+30+s].decode('ascii')==row['member']
        offset+=30+s;obj=zlib.decompressobj(-15)
        payload=obj.decompress(data[offset:offset+m],n+1)
        assert obj.eof and not obj.unconsumed_tail and not obj.unused_data and len(payload)==n and crc32(payload)==c
        offset+=m
        yield i+1,row['member'],sha(payload),payload
    assert offset==len(data)
