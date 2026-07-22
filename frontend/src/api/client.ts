import axios from 'axios';

const client = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
});

// Public mode: request/response interceptors omitted

export const api = {
  // Auth
  auth: {
    register: (data: any) => client.post('/auth/register', data),
    login: (formData: URLSearchParams) => client.post('/auth/login', formData, {
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' }
    }),
    me: () => client.get('/auth/me'),
  },

  // Projects
  projects: {
    list: () => client.get('/projects/'),
    create: (data: any) => client.post('/projects/', data),
    get: (id: number) => client.get(`/projects/${id}`),
    delete: (id: number) => client.delete(`/projects/${id}`),
  },

  // Datasets
  datasets: {
    upload: (formData: FormData) => client.post('/datasets/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' }
    }),
    get: (id: number) => client.get(`/datasets/${id}`),
    getPreview: (id: number, limit = 50) => client.get(`/datasets/${id}/preview?limit=${limit}`),
    getHeatmap: (id: number, target_col?: string) => client.get(`/datasets/${id}/heatmap${target_col ? `?target_column=${target_col}` : ''}`),
    getColumnPlot: (id: number, colName: string, plotType = 'histogram') => 
      client.get(`/datasets/${id}/plot/${colName}?plot_type=${plotType}`),
  },

  // Preprocessing
  preprocessing: {
    run: (data: any) => client.post('/preprocess/run', data),
  },

  // Models
  models: {
    train: (data: any) => client.post('/models/train', data),
    listJobs: (projectId: number) => client.get(`/models/jobs/${projectId}`),
    listRegistry: (projectId: number) => client.get(`/models/registry/${projectId}`),
    deleteModel: (modelId: number) => client.delete(`/models/registry/${modelId}`),
    getDownloadUrl: (modelId: number) => `/api/models/download/${modelId}`,
  },

  // Evaluate & SHAP
  evaluate: {
    predict: (data: any) => client.post('/evaluate/predict', data),
    predictCustom: (data: any) => client.post('/evaluate/predict-custom', data),
    explain: (modelId: number, datasetId: number) => client.get(`/evaluate/explain/${modelId}/dataset/${datasetId}`),
  },

  // Reports
  reports: {
    generate: (data: any) => client.post('/reports/generate', data),
    getDownloadUrl: (reportId: number) => `/api/reports/download/${reportId}`,
  },

  // Dashboard Stats
  dashboard: {
    getStats: () => client.get('/dashboard/stats'),
  },

  // AI Insights
  ai: {
    getDatasetInsights: (datasetId: number) => client.post('/ai/dataset-insights', { dataset_id: datasetId }),
  }
};

export default client;
