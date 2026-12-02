import dpkt, sys, os, socket, collections
def read(path):
    f=open(path,'rb')
    try: r=dpkt.pcapng.Reader(f)
    except Exception:
        f.seek(0); r=dpkt.pcap.Reader(f)
    return f, r
def pkts(path):
    f,r=read(path); out=[]
    for ts,buf in r:
        try:
            eth=dpkt.ethernet.Ethernet(buf); ip=eth.data
            if not isinstance(ip,dpkt.ip.IP): out.append((ts,len(buf),None,None,None,None,None)); continue
            l4=ip.data; sp=getattr(l4,'sport',None); dp=getattr(l4,'dport',None)
            out.append((float(ts),len(buf),socket.inet_ntoa(ip.src),socket.inet_ntoa(ip.dst),sp,dp,ip.p))
        except Exception: out.append((ts,len(buf),None,None,None,None,None))
    f.close(); return out
if __name__=='__main__':
    for p in sys.argv[1:]:
        P=pkts(p)
        c=collections.Counter((a,b,s,d) for _,_,a,b,s,d,_ in P if a)
        tun=[x for x in P if x[4]==4435 or x[5]==4435]
        print(os.path.basename(p), len(P), 'tun4435',len(tun), 'maxlen',max(x[1] for x in P), 'dur %.2f'%(P[-1][0]-P[0][0]), c.most_common(3))
