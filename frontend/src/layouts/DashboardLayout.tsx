import React, { useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { useApp } from '../store/AppContext';
import { api } from '../api/client';
import { 
  LayoutDashboard, Database, SlidersHorizontal, Cpu, 
  Binary, FileText, ChevronDown, 
  Folder, Plus, Menu, X, User
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface DashboardLayoutProps {
  children: React.ReactNode;
}

export const DashboardLayout: React.FC<DashboardLayoutProps> = ({ children }) => {
  const { 
    projects, currentProject, setCurrentProject, fetchProjects 
  } = useApp();
  const location = useLocation();
  
  const [showProjMenu, setShowProjMenu] = useState(false);
  const [showCreateProj, setShowCreateProj] = useState(false);
  const [newProjName, setNewProjName] = useState('');
  const [newProjDesc, setNewProjDesc] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const navItems = [
    { name: 'Dashboard', path: '/', icon: LayoutDashboard },
    { name: 'Datasets', path: '/datasets', icon: Database },
    { name: 'Preprocessing', path: '/preprocessing', icon: SlidersHorizontal },
    { name: 'Model Training', path: '/training', icon: Cpu },
    { name: 'Evaluation', path: '/evaluation', icon: Binary },
    { name: 'Reports', path: '/reports', icon: FileText },
  ];

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProjName.trim()) return;
    try {
      const res = await api.projects.create({ name: newProjName, description: newProjDesc });
      await fetchProjects();
      setCurrentProject(res.data);
      setNewProjName('');
      setNewProjDesc('');
      setShowCreateProj(false);
    } catch (err) {
      console.error('Failed to create project:', err);
    }
  };


  return (
    <div className="min-h-screen bg-[#09090b] text-[#fafafa] flex flex-col md:flex-row">
      
      {/* Mobile Top Bar */}
      <div className="flex md:hidden items-center justify-between p-4 bg-zinc-900/80 border-b border-zinc-800/60 sticky top-0 z-50 backdrop-blur-md">
        <div className="flex items-center gap-2">
          <Cpu className="text-indigo-500 w-6 h-6 animate-pulse" />
          <span className="font-bold tracking-tight text-glow text-lg">AutoML Studio</span>
        </div>
        <button onClick={() => setSidebarOpen(!sidebarOpen)} className="p-1 hover:bg-zinc-800 rounded">
          {sidebarOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
        </button>
      </div>

      {/* Sidebar Panel */}
      <div className={`
        fixed inset-y-0 left-0 z-40 w-64 bg-zinc-950 border-r border-zinc-800/80 flex flex-col transform transition-transform duration-300 ease-in-out md:translate-x-0 md:static md:h-screen
        ${sidebarOpen ? 'translate-x-0' : '-translate-x-full'}
      `}>
        {/* Sidebar Brand Logo */}
        <div className="p-6 border-b border-zinc-800/80 flex items-center gap-3">
          <div className="p-2 bg-indigo-600/20 border border-indigo-500/40 rounded-lg">
            <Cpu className="text-indigo-400 w-6 h-6 animate-pulse" />
          </div>
          <div>
            <h1 className="font-bold text-glow text-base tracking-tight leading-none">AutoML Studio</h1>
            <span className="text-[10px] text-zinc-500 font-medium uppercase tracking-wider">Enterprise AI</span>
          </div>
        </div>

        {/* Project Selector Section */}
        <div className="p-4 border-b border-zinc-850 relative">
          <label className="text-[10px] text-zinc-500 font-semibold uppercase tracking-wider mb-2 block">
            Workspace Project
          </label>
          <button 
            onClick={() => setShowProjMenu(!showProjMenu)}
            className="w-full flex items-center justify-between p-2.5 bg-zinc-900 border border-zinc-800 hover:border-zinc-700 rounded-lg text-left text-sm transition-all"
          >
            <div className="flex items-center gap-2 truncate">
              <Folder className="w-4 h-4 text-indigo-400 shrink-0" />
              <span className="truncate font-medium">{currentProject ? currentProject.name : 'Select Project'}</span>
            </div>
            <ChevronDown className="w-4 h-4 text-zinc-400 shrink-0" />
          </button>

          {/* Project Switcher Dropdown */}
          <AnimatePresence>
            {showProjMenu && (
              <motion.div 
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="absolute left-4 right-4 mt-2 bg-zinc-900 border border-zinc-800 rounded-lg shadow-xl z-50 overflow-hidden"
              >
                <div className="max-h-48 overflow-y-auto p-1.5 space-y-1">
                  {projects.map((p) => (
                    <button
                      key={p.id}
                      onClick={() => {
                        setCurrentProject(p);
                        setShowProjMenu(false);
                      }}
                      className={`w-full text-left p-2 rounded-md text-xs transition-colors flex items-center gap-2 ${
                        currentProject?.id === p.id 
                          ? 'bg-indigo-600/20 text-indigo-400 border border-indigo-500/20' 
                          : 'hover:bg-zinc-800 text-zinc-300'
                      }`}
                    >
                      <Folder className="w-3.5 h-3.5" />
                      <span className="truncate">{p.name}</span>
                    </button>
                  ))}
                  {projects.length === 0 && (
                    <div className="text-[10px] text-zinc-500 text-center p-2">No projects found.</div>
                  )}
                </div>
                
                <button
                  onClick={() => {
                    setShowCreateProj(true);
                    setShowProjMenu(false);
                  }}
                  className="w-full border-t border-zinc-800 p-2 text-center text-xs text-indigo-400 hover:bg-zinc-850 flex items-center justify-center gap-1 font-semibold"
                >
                  <Plus className="w-3.5 h-3.5" /> Create Project
                </button>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Navigation Sidebar List */}
        <nav className="flex-1 p-4 space-y-1.5 overflow-y-auto">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = location.pathname === item.path;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={() => setSidebarOpen(false)}
                className={`
                  flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-all duration-200 border
                  ${isActive 
                    ? 'bg-indigo-600/10 text-indigo-400 border-indigo-500/20 shadow-md shadow-indigo-600/5' 
                    : 'text-zinc-400 border-transparent hover:text-zinc-100 hover:bg-zinc-900/50'
                  }
                `}
              >
                <Icon className={`w-4 h-4 ${isActive ? 'text-indigo-400' : 'text-zinc-400'}`} />
                {item.name}
              </NavLink>
            );
          })}
        </nav>

        {/* Profile Footer */}
        <div className="p-4 border-t border-zinc-850 bg-zinc-950/40">
          <div className="flex items-center gap-2.5 px-2">
            <div className="w-7 h-7 bg-zinc-800 border border-zinc-700 rounded-full flex items-center justify-center shrink-0">
              <User className="w-4 h-4 text-zinc-400" />
            </div>
            <div className="truncate">
              <p className="text-xs font-semibold text-zinc-300 leading-none truncate">Public Account</p>
              <span className="text-[9px] text-zinc-500 font-medium">Free Access Mode</span>
            </div>
          </div>
        </div>
      </div>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col md:h-screen overflow-y-auto bg-zinc-950/20">
        <main className="flex-1 p-6 md:p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>

      {/* Dialog: Create Project */}
      {showCreateProj && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4 z-50">
          <motion.div 
            initial={{ scale: 0.95, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className="bg-zinc-900 border border-zinc-800 w-full max-w-md rounded-xl shadow-2xl p-6"
          >
            <h2 className="text-lg font-semibold mb-4 text-glow">Create New Workspace</h2>
            <form onSubmit={handleCreateProject} className="space-y-4">
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Project Name</label>
                <input 
                  type="text" 
                  value={newProjName}
                  onChange={(e) => setNewProjName(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-sm text-zinc-200 focus:border-indigo-500" 
                  placeholder="churn-prediction-system"
                  required
                />
              </div>
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Description</label>
                <textarea 
                  value={newProjDesc}
                  onChange={(e) => setNewProjDesc(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-sm text-zinc-200 focus:border-indigo-500 h-20 resize-none" 
                  placeholder="AI prediction project evaluating churn rates across Q1 users."
                />
              </div>
              <div className="flex items-center justify-end gap-3 pt-2">
                <button 
                  type="button"
                  onClick={() => setShowCreateProj(false)}
                  className="px-4 py-2 border border-zinc-800 text-zinc-400 hover:text-zinc-200 text-sm font-semibold rounded-lg"
                >
                  Cancel
                </button>
                <button 
                  type="submit"
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-semibold rounded-lg shadow-lg shadow-indigo-600/20"
                >
                  Create Project
                </button>
              </div>
            </form>
          </motion.div>
        </div>
      )}
    </div>
  );
};
