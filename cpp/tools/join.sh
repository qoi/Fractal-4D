#!/bin/sh
# Join PPM frames rendered by several shards/machines into one video.
# usage: tools/join.sh FRAMES_DIR FPS OUT.mp4
set -e
ffmpeg -y -framerate "$2" -i "$1/frame_%06d.ppm" -c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p -movflags +faststart "$3"
