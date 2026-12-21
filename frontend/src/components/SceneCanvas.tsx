import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import DemoScene from '../scenes/DemoScene';

// preserveDrawingBuffer lets us grab frames from the canvas later (scene -> image).
export default function SceneCanvas() {
  return (
    <Canvas camera={{ position: [3, 3, 3] }} gl={{ preserveDrawingBuffer: true }}>
      <ambientLight intensity={0.4} />
      <directionalLight position={[5, 5, 5]} />
      <DemoScene />
      <OrbitControls />
    </Canvas>
  );
}
