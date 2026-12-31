/* Telling the monitor what things are: click on one, or drag a box around it, and type its name. The
   recognising is done by the monitor, in teach.py. */
const Names=(()=>{
const CYAN='#64dcff',AMBER='#ffb454';
const FONT='"JetBrainsMono Nerd Font","JetBrains Mono",monospace';
const LEAST=16;                     // a smaller box is a click, in pixels of the camera picture
let box=null,from=null,place=null,frame=[1280,720],things=[],open=false;
const $=id=>document.getElementById(id);

function tell(text,bad){$('nametext').textContent=text;$('nametext').classList.toggle('bad',!!bad)}
function step(){
  $('nameform').hidden=!box;
  tell(box?'What is this?':'Click on a thing, or drag a box around it.');
}
function choose(found,guess){
  box=found;step();
  if(box){$('thing').value='';$('thing').placeholder=guess?`maybe ${guess}`:'for example hat';$('thing').focus()}
}

/* ---- pointing ---- */
function at(e){
