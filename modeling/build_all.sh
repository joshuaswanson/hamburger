#!/bin/zsh
# build_all.sh hamburger|taco
set -e
cd "${0:h}/.."
dish=${1:?hamburger or taco}
build=(blender -b --python-exit-code 1 -P modeling/build_$dish.py --)
log=/tmp/$dish
case $dish in
  hamburger)
    lit=(Bun_Bottom,Bun_Top,Cheese,Patty,Sauce,Onion_1,Onion_2,Onion_3
         Lettuce_1,Lettuce_2,Tomato_1,Tomato_2,Tomato_3,Pickle_1,Pickle_2,Pickle_3,Pickle_4,Onion_4,Onion_5,Onion_6)
    [ -f modeling/baked_maps/sauce_flow.npz ] || blender -b --python-exit-code 1 -P modeling/sauce_flow.py > ${log}_sauce.log 2>&1 ;;
  taco)
    lit=(Beef Shell,Cream Lettuce,Tomato,Cheese)
    [ -f modeling/baked_maps/taco/filling.npz ] || uv run --no-project --with numpy,scipy python modeling/taco_fill.py > ${log}_fill.log 2>&1 ;;
esac
wait_all() { for job in $jobs; do wait $job; done; jobs=() }
jobs=()
for shard in 0 1 2; do
  $build --bake=$shard/3 > ${log}_bake_$shard.log 2>&1 & jobs+=($!)
done
wait_all
for output in export assembled reference exploded; do
  $build --$output > ${log}_$output.log 2>&1 & jobs+=($!)
done
wait_all
for foods in $lit; do
  $build --light=$foods > ${log}_light_${foods%%,*}.log 2>&1 & jobs+=($!)
done
wait_all
uv run --with pillow python modeling/lighten_glb.py $dish
