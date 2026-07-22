import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppProvider } from './store/AppContext';
import { DashboardLayout } from './layouts/DashboardLayout';

// Import Pages
import { Dashboard } from './pages/Dashboard';
import { Datasets } from './pages/Datasets';
import { Preprocessing } from './pages/Preprocessing';
import { Training } from './pages/Training';
import { Evaluation } from './pages/Evaluation';
import { Reports } from './pages/Reports';

// Initialize TanStack Query Client
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: false,
    },
  },
});

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <AppProvider>
        <Router>
          <Routes>
            {/* All routes are public and wrapped directly with DashboardLayout */}
            <Route 
              path="/" 
              element={
                <DashboardLayout>
                  <Dashboard />
                </DashboardLayout>
              } 
            />
            <Route 
              path="/datasets" 
              element={
                <DashboardLayout>
                  <Datasets />
                </DashboardLayout>
              } 
            />
            <Route 
              path="/preprocessing" 
              element={
                <DashboardLayout>
                  <Preprocessing />
                </DashboardLayout>
              } 
            />
            <Route 
              path="/training" 
              element={
                <DashboardLayout>
                  <Training />
                </DashboardLayout>
              } 
            />
            <Route 
              path="/evaluation" 
              element={
                <DashboardLayout>
                  <Evaluation />
                </DashboardLayout>
              } 
            />
            <Route 
              path="/reports" 
              element={
                <DashboardLayout>
                  <Reports />
                </DashboardLayout>
              } 
            />

            {/* Fallback route redirect */}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Router>
      </AppProvider>
    </QueryClientProvider>
  );
};

export default App;
