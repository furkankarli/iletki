# Open CASCADE (OCCT) adapter of the cross-library comparison, run by DRAWEXE:
#   COMPARE_JOB=<job.txt> DRAWEXE -b -f adapter.tcl
#
# Loads the shared GLB through XDE (`ReadGltf`) and displays it shaded in an off-screen
# (virtual) V3d view, which is how OCCT-based CAD viewers show imported models. Each measured
# frame sets the camera pose, redraws, and reads one pixel back to wait for GL completion,
# matching the synchronized-latency boundary of the other adapters. 3D suites only: OCCT has
# no comparable loader for the 2D segment or LAS datasets.

pload XDE VISUALIZATION

proc read_job {path} {
  set f [open $path r]
  set text [read $f]
  close $f
  set job [dict create]
  foreach line [split $text "\n"] {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    set i [string first "=" $line]
    if {$i < 0} { continue }
    dict set job [string trim [string range $line 0 [expr {$i - 1}]]] \
        [string trim [string range $line [expr {$i + 1}] end]]
  }
  return $job
}

proc read_cameras {path} {
  set f [open $path r]
  set poses {}
  foreach line [split [read $f] "\n"] {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} { continue }
    if {[lindex $line 0] ne "persp"} { error "OCCT adapter supports perspective poses only" }
    lappend poses [lrange $line 1 end]
  }
  close $f
  return $poses
}

proc apply_pose {pose} {
  lassign $pose ex ey ez tx ty tz ux uy uz fovy near far
  vviewparams -eye $ex $ey $ez -at $tx $ty $tz -up $ux $uy $uz
}

proc now_ms {} { return [expr {[clock microseconds] / 1000.0}] }

set job [read_job $env(COMPARE_JOB)]
if {[dict get $job suite] ne "3d"} {
  puts "SKIP: OCCT adapter supports the 3d suite only"
  exit
}
set poses [read_cameras [dict get $job cameras]]
set npose [llength $poses]
set width [dict get $job width]
set height [dict get $job height]

# Context and view exist before the clock starts, as in every adapter.
vinit -name compare -width $width -height $height -virtual 1
vrenderparams -msaa [dict get $job msaa]
# OCCT takes linear RGB and encodes it to sRGB on output: convert the sRGB8 background.
proc srgb8_to_linear {c} {
  set s [expr {$c / 255.0}]
  if {$s <= 0.04045} { return [expr {$s / 12.92}] }
  return [expr {pow(($s + 0.055) / 1.055, 2.4)}]
}
lassign [split [dict get $job background_rgba8] ","] br bg bb
vbackground -color [srgb8_to_linear $br] [srgb8_to_linear $bg] [srgb8_to_linear $bb]
vreadpixel 1 1 rgb

# Long device names wrap onto the next line of the report, so match across the newline.
set glinfo [vglinfo]
set renderer "unknown"
set glversion ""
regexp {GLdevice:\s*([^\n]+)} $glinfo -> renderer
regexp {GLversion:\s*([^\n]+)} $glinfo -> glversion
set renderer [string trim "$renderer $glversion"]
puts "RENDERER: $renderer"
set version [dversion]
regexp {Open CASCADE Technology ([0-9.]+)} $version -> version
set out [open [dict get $job out_csv] a]
set prefix "occt,$version,\"$renderer\",[dict get $job scenario],[dict get $job run]"

set t0 [now_ms]
# XDE documents default to millimeters and glTF is in meters: reading into a default document
# scales the model by 1000. A meter document keeps coordinates identical to the camera poses.
XNewDoc doc
XSetLengthUnit doc m
ReadGltf doc [dict get $job dataset] -parallel on -noCreateDoc
XDisplay doc -dispMode 1
# Displaying a document resets the view camera: set the projection afterwards.
lassign [lindex $poses 0] - - - - - - - - - fovy
vcamera -persp -fovy $fovy
if {[dict get $job style.backface_culling] eq "true"} {
  vaspects -faceCulling back
}
set load_ms [expr {[now_ms] - $t0}]
apply_pose [lindex $poses 0]
vrepaint
vreadpixel 1 1 rgb
set ttfp [expr {[now_ms] - $t0}]
puts $out "$prefix,load,-1,$load_ms,"
puts $out "$prefix,ttfp,-1,$ttfp,"

set warmup [dict get $job warmup]
set frames [dict get $job frames]
for {set i 0} {$i < $warmup} {incr i} {
  apply_pose [lindex $poses [expr {$i % $npose}]]
  vrepaint
  vreadpixel 1 1 rgb
}
for {set i 0} {$i < $frames} {incr i} {
  apply_pose [lindex $poses [expr {($warmup + $i) % $npose}]]
  set t [now_ms]
  vrepaint
  set cpu [expr {[now_ms] - $t}]
  vreadpixel 1 1 rgb
  set wall [expr {[now_ms] - $t}]
  puts $out "$prefix,frame,$i,$wall,cpu_ms=$cpu"
}

# OpenGL has no explicit frames-in-flight control; the driver queues as it sees fit.
set tp [dict get $job throughput_frames]
set t [now_ms]
for {set i 0} {$i < $tp} {incr i} {
  apply_pose [lindex $poses [expr {$i % $npose}]]
  vrepaint
}
vreadpixel 1 1 rgb
set total [expr {[now_ms] - $t}]
puts $out "$prefix,throughput,-1,[expr {$total / double($tp)}],frames=$tp;in_flight=driver;total_ms=$total"
close $out

apply_pose [lindex $poses [expr {[dict get $job screenshot_frame] % $npose}]]
vrepaint
set shot "[dict get $job shot].png"
vdump $shot
puts "\[occt [dict get $job scenario]\] ttfp=${ttfp}ms load=${load_ms}ms shot=$shot"
exit
