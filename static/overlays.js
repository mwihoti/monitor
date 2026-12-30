/* What can be laid over every view: movement arrows, predictions, the heat map, and the ruler that
   teaches the monitor what a centimetre is. The measuring itself is done by the monitor. */
const Overlays=(()=>{
const TOOLS=[
  ['arrows','Arrows','a','Where everything that moves is heading'],
  ['ahead','Predict','p','Where hands and people will be in ¼, ½ and 1 second; circles hold them 4 times out of 5'],
  ['heat','Heat map','h','Where people spent their time (not in the 3D views)'],
