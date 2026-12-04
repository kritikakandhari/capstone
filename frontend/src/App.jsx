import { Route, Routes } from 'react-router-dom'
import GpuWorker from './pages/GpuWorker'
import Layout from './components/Layout'
import { NotFound } from './components/ui'
import Demo from './pages/Demo'
import Home from './pages/Home'
import Enhance from './pages/Enhance'
import History from './pages/History'
import Login from './pages/Login'
import Dashboard from './pages/Dashboard'
import About from './pages/About'
import Reconstruction from './pages/Reconstruction'
import Results from './pages/Results'
import Compare from './pages/Compare'
import Depth from './pages/Depth'
import Viewer from './pages/Viewer'
import Research from './pages/Research'

const GPU = 'A CUDA GPU worker (Nerfstudio training cannot run on CPU).'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="demo" element={<Demo />} />
        <Route path="enhance" element={<Enhance />} />
        <Route path="history" element={<History />} />
        <Route path="login" element={<Login />} />
        <Route path="dashboard" element={<Dashboard />} />
        <Route path="about" element={<About />} />
        <Route path="reconstruction" element={<Reconstruction />} />
        <Route path="reconstruction/:rid/results" element={<Results />} />
        <Route path="viewer" element={<Viewer />} />
        <Route path="gpu" element={<GpuWorker />} />
        <Route path="depth" element={<Depth />} />
        <Route path="research" element={<Research />} />
        <Route path="compare" element={<Compare />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
