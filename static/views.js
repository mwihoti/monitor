/* Ways of seeing the picture: real, 3D, robot, X-ray, black and white.

   The graphics chip redraws the camera picture (or a photo) on a canvas on top of it. For the two
   3D views every pixel is pushed back by its distance, which the monitor estimates on request. */
const Views=(()=>{
