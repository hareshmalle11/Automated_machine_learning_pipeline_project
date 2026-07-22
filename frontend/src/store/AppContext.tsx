import React, { createContext, useContext, useState, useEffect } from 'react';
import { api } from '../api/client';

interface AppContextType {
  user: any;
  setUser: (user: any) => void;
  projects: any[];
  currentProject: any | null;
  setCurrentProject: (project: any) => void;
  currentDataset: any | null;
  setCurrentDataset: (dataset: any) => void;
  currentModel: any | null;
  setCurrentModel: (model: any) => void;
  fetchProjects: () => Promise<void>;
  logout: () => void;
  loading: boolean;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<any>({ email: "public@automl.ai", id: 1 });
  const [projects, setProjects] = useState<any[]>([]);
  const [currentProject, setCurrentProjectState] = useState<any | null>(null);
  const [currentDataset, setCurrentDataset] = useState<any | null>(null);
  const [currentModel, setCurrentModel] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);

  // Custom setter to cache selected project
  const setCurrentProject = (project: any) => {
    setCurrentProjectState(project);
    if (project) {
      localStorage.setItem('selectedProjectId', String(project.id));
    } else {
      localStorage.removeItem('selectedProjectId');
    }
    // Clear dataset and model when project changes
    setCurrentDataset(null);
    setCurrentModel(null);
  };

  const fetchProjects = async () => {
    try {
      const res = await api.projects.list();
      setProjects(res.data);
      
      // Auto-restore cached project if still valid
      const cachedId = localStorage.getItem('selectedProjectId');
      if (cachedId) {
        const found = res.data.find((p: any) => p.id === Number(cachedId));
        if (found) {
          setCurrentProjectState(found);
        }
      }
    } catch (err) {
      console.error('Failed to load projects:', err);
    }
  };

  const logout = () => {
    localStorage.removeItem('selectedProjectId');
    setProjects([]);
    setCurrentProjectState(null);
    setCurrentDataset(null);
    setCurrentModel(null);
  };

  // Restore session
  useEffect(() => {
    const restoreSession = async () => {
      // Bypassed auth: always fetch projects directly
      await fetchProjects();
      setLoading(false);
    };
    restoreSession();
  }, []);

  return (
    <AppContext.Provider
      value={{
        user,
        setUser,
        projects,
        currentProject,
        setCurrentProject,
        currentDataset,
        setCurrentDataset,
        currentModel,
        setCurrentModel,
        fetchProjects,
        logout,
        loading,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = () => {
  const context = useContext(AppContext);
  if (context === undefined) {
    throw new Error('useApp must be used within an AppProvider');
  }
  return context;
};
