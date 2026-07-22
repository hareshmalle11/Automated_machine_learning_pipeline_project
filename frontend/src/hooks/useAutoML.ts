import { useQuery } from '@tanstack/react-query';
import { api } from '../api/client';

export const useProjects = () => {
  return useQuery({
    queryKey: ['projects'],
    queryFn: () => api.projects.list().then(res => res.data)
  });
};

export const useDashboardStats = (enabled: boolean) => {
  return useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: () => api.dashboard.getStats().then(res => res.data),
    enabled
  });
};

export const useDatasets = (projectId: number | undefined) => {
  return useQuery({
    queryKey: ['datasets', projectId],
    queryFn: () => api.projects.get(projectId!).then(res => res.data.datasets || []),
    enabled: !!projectId
  });
};

export const useTrainingJobs = (projectId: number | undefined) => {
  return useQuery({
    queryKey: ['training-jobs', projectId],
    queryFn: () => api.models.listJobs(projectId!).then(res => res.data),
    enabled: !!projectId,
    refetchInterval: (query) => {
      // Poll if any job is currently training
      const jobs = query.state.data;
      if (Array.isArray(jobs) && jobs.some((j: any) => j.status === 'training' || j.status === 'pending')) {
        return 3000; // Poll every 3 seconds
      }
      return false;
    }
  });
};

export const useModelRegistry = (projectId: number | undefined) => {
  return useQuery({
    queryKey: ['model-registry', projectId],
    queryFn: () => api.models.listRegistry(projectId!).then(res => res.data),
    enabled: !!projectId
  });
};
