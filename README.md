/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect } from 'react';
import { CreditRecord, ModelSettings, TrainedModel, ModelMetrics } from './types';
import { generateDataset, runModelLifecycle } from './mlEngine';
import DatasetManager from './components/DatasetManager';
import ModelTrainer from './components/ModelTrainer';
import MetricsVisualizer from './components/MetricsVisualizer';
import TreeVisualizer from './components/TreeVisualizer';
import PredictionPlayground from './components/PredictionPlayground';
import AIAssistant from './components/AIAssistant';
import { Sparkles, BarChart2, TrendingUp, Cpu, Compass, BookOpen } from 'lucide-react';

export default function App() {
  // Global states
  const [dataset, setDataset] = useState<CreditRecord[]>([]);
  const [noiseLevel, setNoiseLevel] = useState<number>(0.15);
  const [useFeatureEngineering, setUseFeatureEngineering] = useState<boolean>(true);
  
  const [settings, setSettings] = useState<ModelSettings>({
    modelType: 'logistic_regression',
    // LR
    learningRate: 0.05,
    maxEpochs: 200,
    l2Regularization: 0.1,
    // DT
    maxDepth: 4,
    minSamplesSplit: 5,
    dtCriterion: 'gini',
    // RF
    numEstimators: 15,
    rfMaxDepth: 4,
    rfFeatureSampleRate: 0.7
  });

  const [trainedModel, setTrainedModel] = useState<TrainedModel | null>(null);
  const [trainMetrics, setTrainMetrics] = useState<ModelMetrics | null>(null);
  const [testMetrics, setTestMetrics] = useState<ModelMetrics | null>(null);
  const [isTraining, setIsTraining] = useState<boolean>(false);

  // Initialize dataset and default model on first load
  useEffect(() => {
    // Generate default dataset (500 instances with 15% boundary noise and enabled feature engineering)
    const defaultData = generateDataset(500, 0.15, true);
    setDataset(defaultData);

    const baseFeatures = ['income', 'debts', 'paymentHistoryScore', 'creditCardUtilization', 'savings', 'employmentYears', 'age'];
    const engineeredFeatures = ['debtToIncome', 'savingsToIncome', 'isHighUtilization', 'isPoorHistory', 'reserveRatio'];
    const featuresList = [...baseFeatures, ...engineeredFeatures];

    // Auto-run training
    const { trainedModel: model, trainMetrics: trainMet, testMetrics: testMet } = runModelLifecycle(
      defaultData,
      featuresList,
      {
        modelType: 'logistic_regression',
        learningRate: 0.05,
        maxEpochs: 200,
        l2Regularization: 0.1,
        maxDepth: 4,
        minSamplesSplit: 5,
        dtCriterion: 'gini',
        numEstimators: 15,
        rfMaxDepth: 4,
        rfFeatureSampleRate: 0.7
      },
      85
    );

    setTrainedModel(model);
    setTrainMetrics(trainMet);
    setTestMetrics(testMet);
  }, []);

  // Update engineered values if engineered status is updated mid-session
  const handleFeatureEngineeringToggle = (active: boolean) => {
    setUseFeatureEngineering(active);
    
    // Recalculate columns for current dataset instantly
    const updatedData = dataset.map(rec => {
      const copy = { ...rec };
      if (active) {
        // Compute engineered features
        copy.debtToIncome = parseFloat((copy.debts / (copy.income + 1)).toFixed(4));
        copy.savingsToIncome = parseFloat((copy.savings / (copy.income + 1)).toFixed(4));
        copy.isHighUtilization = copy.creditCardUtilization > 70 ? 1 : 0;
        copy.isPoorHistory = copy.paymentHistoryScore < 85 ? 1 : 0;
        copy.reserveRatio = parseFloat((copy.savings / (copy.debts + 1)).toFixed(4));
      } else {
        // Delete engineered features
        delete copy.debtToIncome;
        delete copy.savingsToIncome;
        delete copy.isHighUtilization;
        delete copy.isPoorHistory;
        delete copy.reserveRatio;
      }
      return copy;
    });

    setDataset(updatedData);
  };

  const handleTrainModel = () => {
    setIsTraining(true);
    
    // Defer thread execution slightly to render spinner animation
    setTimeout(() => {
      const baseFeatures = ['income', 'debts', 'paymentHistoryScore', 'creditCardUtilization', 'savings', 'employmentYears', 'age'];
      const engineeredFeatures = ['debtToIncome', 'savingsToIncome', 'isHighUtilization', 'isPoorHistory', 'reserveRatio'];
      
      const activeFeatures = useFeatureEngineering 
        ? [...baseFeatures, ...engineeredFeatures]
        : baseFeatures;

      try {
        const { trainedModel: model, trainMetrics: trainMet, testMetrics: testMet } = runModelLifecycle(
          dataset,
          activeFeatures,
          settings,
          85 // 85% Train set / 15% Test set
        );

        setTrainedModel(model);
        setTrainMetrics(trainMet);
        setTestMetrics(testMet);
      } catch (err) {
        console.error("Critical error compiling model weights:", err);
      } finally {
        setIsTraining(false);
      }
    }, 120);
  };

  const activeFeatures = useFeatureEngineering 
    ? ['income', 'debts', 'paymentHistoryScore', 'creditCardUtilization', 'savings', 'employmentYears', 'age', 'debtToIncome', 'savingsToIncome', 'isHighUtilization', 'isPoorHistory', 'reserveRatio']
    : ['income', 'debts', 'paymentHistoryScore', 'creditCardUtilization', 'savings', 'employmentYears', 'age'];

  return (
    <div className="min-h-screen bg-slate-50/50 pb-12 font-sans overflow-x-hidden md:px-0 px-2 lg:px-4">
      {/* Visual Header Grid */}
      <header className="bg-white border-b border-gray-150 py-6 mb-8 px-6 shadow-xs relative">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-indigo-50 text-indigo-700 rounded-full text-[10px] font-bold tracking-wider uppercase mb-1">
              <Cpu className="w-3.5 h-3.5" />
              Machine Learning Underwriter Studio
            </div>
            <h1 className="font-sans font-bold tracking-tight text-gray-900 text-2xl lg:text-3xl">
              Credit Scoring Model
            </h1>
            <p className="text-xs text-gray-500 max-w-2xl font-sans mt-0.5 leading-relaxed">
              Compile and train Logistic Regression, Decision tree boundaries, or Random Forest ensembles natively. Add advanced Interaction features to test prediction probabilities dynamically with expert AI audits.
            </p>
          </div>

          <div className="flex items-center gap-4 text-xs">
            <div className="bg-gray-100 border border-gray-200 px-3 py-1.5 rounded-lg font-mono flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block animate-pulse"></span>
              Core engine: Node + Pure TS ML
            </div>
          </div>
        </div>
      </header>

      {/* Main Studio Workspace Grid */}
      <main className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6 px-1 lg:px-6">
        
        {/* LEFT COLUMN: Data generation and Hyperparameter controls */}
        <div className="lg:col-span-12 xl:col-span-5 space-y-6">
          
          <DatasetManager
            dataset={dataset}
            onDatasetChange={setDataset}
            noiseLevel={noiseLevel}
            onNoiseLevelChange={setNoiseLevel}
            useFeatureEngineering={useFeatureEngineering}
            onFeatureEngineeringChange={handleFeatureEngineeringToggle}
          />

          <ModelTrainer
            settings={settings}
            onSettingsChange={setSettings}
            onTrain={handleTrainModel}
            isTraining={isTraining}
          />

          <PredictionPlayground
            trainedModel={trainedModel}
            useFeatureEngineering={useFeatureEngineering}
          />

        </div>

        {/* RIGHT COLUMN: Performance indicators, Trees outputs, and AI Reports */}
        <div className="lg:col-span-12 xl:col-span-7 space-y-6">

          <MetricsVisualizer
            trainMetrics={trainMetrics}
            testMetrics={testMetrics}
            modelType={settings.modelType}
          />

          <TreeVisualizer
            trainedModel={trainedModel}
          />

          <AIAssistant
            modelType={settings.modelType}
            datasetSize={dataset.length}
            features={activeFeatures}
            trainMetrics={trainMetrics}
            testMetrics={testMetrics}
            trainedModel={trainedModel}
          />

        </div>

      </main>
    </div>
  );
}
# CodeAlpha_Project-Credit-Scoring-Model-
