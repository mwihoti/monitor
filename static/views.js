/* Ways of seeing the picture: real, 3D, robot, X-ray, black and white.

   The graphics chip redraws the camera picture (or a photo) on a canvas on top of it. For the two
   3D views every pixel is pushed back by its distance, which the monitor estimates on request. */
const Views=(()=>{
const MODES=[
  ['real','Real','What the camera sees'],
  ['3d','3D','The picture with depth. Drag to look around, scroll to zoom, double-click to reset'],
  ['robot','Robot','Distance as a machine sees it: amber is near, blue is far. Drag to look around'],
  ['xray','X-ray','An X-ray look. It is an effect: it does not see through things'],
