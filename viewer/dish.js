import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { lightFromBlender } from './bakedLight.js';

/** Loads a dish's model and the light baked for it; `parts` pairs each movable piece with its layer. */
export async function cook(dish, isSmall, onProgress) {
  const folder = `${import.meta.env.BASE_URL}${dish.name}`;
  const { scene: model } = await new GLTFLoader().loadAsync(`${folder}/${dish.name}${isSmall ? '_small' : ''}.glb`, ({ lengthComputable, loaded, total }) => {
    if (lengthComputable) onProgress(loaded / total);
  });
  const foods = [];
  const parts = [];
  model.traverse((node) => {
    if (node.isMesh) {
      node.userData.studioMaterial = node.material;
      foods.push(node);
    }
    const layer = dish.layers.findIndex((prefix) => node.name.startsWith(prefix));
    if (layer >= 0) parts.push({ node, layer, home: node.position.clone() });
  });
  await Promise.all(foods.map(async (food) => {
    if (!dish.unlit.some((prefix) => food.name.startsWith(prefix))) food.material = await lightFromBlender(food.material, food.name, `${folder}/light`);
    for (const map of [food.material.map, food.material.normalMap, food.material.roughnessMap]) {
      if (map) map.anisotropy = 8;
    }
  }));
  return { ...dish, ...dish.prepare?.(parts), model, parts };
}

/** Hands back the memory a dish holds, pictures decoded by the browser included. */
export function clearAway({ model }) {
  model.removeFromParent();
  model.traverse((food) => {
    if (!food.isMesh) return;
    food.geometry.dispose();
    for (const material of new Set([food.material, food.userData.studioMaterial])) {
      const textures = [...Object.values(material), ...(material.userData.lightMaps ?? [])].filter((value) => value?.isTexture);
      for (const texture of textures) {
        texture.dispose();
        texture.source.data?.close?.();
      }
      material.dispose();
    }
  });
}
