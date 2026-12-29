/* The maths view: what the monitor measures, drawn over the picture.

   Outlines, angles and certainty come from the monitor. The small squares are corners found here, in
   every picture: places where the brightness changes in two directions, which is what machines
   follow to see movement. */
const Maths=(()=>{
const W=320,H=180;                  // corners are searched in a small copy
const MOST=70,CELL=14;              // at most this many, and one per cell
const STRONG=900;                   // weaker corners are noise
const JUMP=9;                       // a corner moves at most this far between two pictures
const TRAIL=2500;                   // the path of a hand stays this long, in milliseconds
const LINK=.13;                     // corners closer than this share of the width are joined
const FULL=6;                       // things that get all their numbers; the others only a name
const CYAN='#64dcff',AMBER='#ffb454',WHITE='#eafaff',GREEN='#6ee7a8';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const HANDS=[[9,'left hand'],[10,'right hand']];
let small=null,corners=[],next=1,paths=new Map(),speeds=new Map(),before=null;

/* ---- corners ---- */
