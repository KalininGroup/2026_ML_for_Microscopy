"""Make web/sim.html from the official page. Only the drawing is changed: WebGL, and the last picture is kept so it can be read."""
import sys
s = open(sys.argv[1]).read(); h = '<head><meta charset="utf-8">'; assert s.count(h) == 1
s = s.replace(h, h + '''
<!-- UCF TEM twin (github.com/cab-ucf/tem_sim, GPL-3.0-or-later), revision 1cd7776. Only change: the next script makes the page draw with WebGL and keep its last picture, so that the picture can be read. -->
<script>try{Object.defineProperty(navigator,"gpu",{value:undefined})}catch{}
{const g=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(t,a){return g.call(this,t,/webgl/.test(t)?{...(a||{}),preserveDrawingBuffer:true}:a)}}</script>''')
open(sys.argv[2], "w").write(s)
