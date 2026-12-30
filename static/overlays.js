/* What can be laid over every view: movement arrows, predictions, the heat map, and the ruler that
   teaches the monitor what a centimetre is. The measuring itself is done by the monitor. */
const Overlays=(()=>{
const TOOLS=[
  ['arrows','Arrows','a','Where everything that moves is heading'],
  ['ahead','Predict','p','Where hands and people will be in ¼, ½ and 1 second; circles hold them 4 times out of 5'],
  ['heat','Heat map','h','Where people spent their time (not in the 3D views)'],
  ['measure','Measure','m','Teach the monitor real sizes: draw a line over something you have measured'],
];
const CYAN='#64dcff',AMBER='#ffb454',GREEN='#6ee7a8',WHITE='#eafaff';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const LASTS=450;                    // an arrow fades out in this time, in milliseconds
const AHEAD=.3;                     // an arrow is as long as the way made in this time, in seconds
const LONGEST=110,SHORTEST=22;       // but within these lengths, in pixels of the screen
const QUICK=700;                    // from this speed on an arrow is fully amber
