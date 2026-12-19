import json,sys,urllib.request,urllib.parse
T=json.load(open('d11/badger.json'))['token']
root=json.load(open('d11/root.json'))
drive=root['parentReference']['driveId']
H={'Authorization':'Badger '+T,'Prefer':'autoredeem','User-Agent':'Mozilla/5.0'}
out=[]
def ls(iid,path):
    url=f"https://my.microsoftpersonalcontent.com/_api/v2.0/drives/{drive}/items/{urllib.parse.quote(iid)}/children?%24top=1000&%24select=id,name,size,folder,file,@content.downloadUrl"
    while url:
        r=json.load(urllib.request.urlopen(urllib.request.Request(url,headers=H),timeout=60))
        for c in r['value']:
            p=path+'/'+c['name']
            if 'folder' in c:
                print('DIR',c['size'],p,'children',c['folder'].get('childCount')); ls(c['id'],p)
            else:
                out.append({'path':p,'size':c['size'],'id':c['id'],'url':c.get('@content.downloadUrl')})
        url=r.get('@odata.nextLink')
ls(root['id'],'')
json.dump(out,open('d11/files.json','w'))
import collections,os
ext=collections.Counter(os.path.splitext(o['path'])[1].lower() for o in out)
print('files',len(out),'total_bytes',sum(o['size'] for o in out)); print(ext)
by=collections.defaultdict(list)
for o in out: by[os.path.splitext(o['path'])[1].lower()].append(o['size'])
for k,v in by.items(): print(k,'n',len(v),'min',min(v),'max',max(v),'sum',sum(v))
for o in out[:6]+[o for o in out if os.path.splitext(o['path'])[1].lower() not in ('.tif','.tiff','.png','.jpg','.bmp')][:15]: print(o['size'],o['path'],'url' if o['url'] else 'NOURL')
