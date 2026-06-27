clc
close all

function logpost  = compute_logposterior_garch(theta, log_returns, only_likelihood)

    if nargin < 3
        only_likelihood = false;
    end

    % Parameters
    mu = theta(1);      
    omega = theta(2);   
    alpha = theta(3);   
    beta = theta(4);     

    T = length(log_returns);

    % Protection against illegal parameters
    if omega <= 1e-8 || alpha <= 1e-5 || beta <= 1e-5 || (alpha + beta >= 1) 
        logpost = -Inf;
        return;
    end

    sigma2 = zeros(T, 1);
    
    % Compute variance of log_returns as sigma^2(1)
    sigma2(1) = var(log_returns);
 
    % GARCH(1,1) volatility dynamics
    % Compute log-likelihood 
    logL = 0;
    for t = 2:T
        sigma2(t) = omega + alpha * (log_returns(t-1) - mu)^2 + beta * sigma2(t-1);
        
        logL = logL + (-0.5 * log(2*pi) - 0.5 * log(sigma2(t)) - 0.5 * (log_returns(t) - mu)^2 / sigma2(t));
    end

    if only_likelihood
        logpost = logL;
        return;
    end

    % Priors chosen via literature and trial and error
    % mu prior ~ N(0,0.1)
    logP_mu = -0.5 * log(2*pi*0.1^2) - 0.5 * (mu^2) / 0.1^2;

    % omega prior ~ Gamma(3, 0.01)
    logP_omega = (3 - 1) * log(omega) - omega / 0.01 - 3 * log(0.01) - gammaln(3);

    % alpha prior ~ Beta(6,54) -> to keep it in [0, 1] near 0.1
    logB_alpha = gammaln(6) + gammaln(54) - gammaln(6 + 54);
    logP_alpha = (6 - 1) * log(alpha) + (54 - 1) * log(1 - alpha) - logB_alpha;

    % beta prior ~ Beta(18,3) -> to keep it in [0, 1] near 0.88
    logB_beta = gammaln(18) + gammaln(3) - gammaln(18 + 3);
    logP_beta = (18 - 1) * log(beta) + (3 - 1) * log(1 - beta) - logB_beta;
    
    logP = logP_mu + logP_omega + logP_alpha + logP_beta;
    logpost = logL + logP;
end

function [samples, logpost_vals] = metropolis_hastings(log_returns, n_iter, sigma_p)
    x = [0, 0.003, 0.1, 0.8]; % Starting guess        

    samples = zeros(n_iter, 4);  
    samples(1, :) = x;  % first sample

    logpost_vals = zeros(n_iter, 1);
    logpost_x = compute_logposterior_garch(x, log_returns); 
    logpost_vals(1) = logpost_x;

    accepted = 0;

    for i = 2:n_iter

        % Making sure the proposal is within the parameters valid range
        valid = false;
        while ~valid
            proposal = x + sigma_p .* randn(1,4);
            valid = (proposal(2) > 1e-8 && proposal(3) > 1e-5 && proposal(4) > 1e-5 && (proposal(3) + proposal(4) < 1));
        end

        logpost_prop = compute_logposterior_garch(proposal, log_returns);

        U = rand;

        p = min(1, exp(logpost_prop - logpost_x)); 

        if U < p
            x = proposal;
            logpost_x = logpost_prop;
            accepted = accepted + 1;
        end

        samples(i, :) = x;
        logpost_vals(i) = logpost_x;
    end

    acceptance_rate = accepted / n_iter;
    fprintf('Acceptance rate: %.2f%%\n', acceptance_rate * 100);
end

function plot_mcmc_diagnostics(samples, burn_in, param_names)
    samples_post = samples(burn_in+1:end, :);
    n_params = size(samples, 2);

    figure('Name', 'MCMC Diagnostics', 'Position', [100 100 1200 800]);

    for i = 1:n_params

        % Trace plots after burn-in
        subplot(n_params, 2, (i-1)*2 + 1);
        plot(samples_post(:, i), 'b');
        title(['Trace - ', param_names{i}]);
        xlabel('Iteration');
        ylabel(param_names{i});
        xlim([0, 1350000])
        grid on;

        % Histograms of accepted samples
        subplot(n_params, 2, (i-1)*2 + 2);
        histogram(samples_post(:, i), 50, 'FaceColor', 'blue', 'FaceAlpha', 0.7, 'EdgeColor', 'none');
        title(['Posterior samples - ', param_names{i}]);
        xlabel(param_names{i});
        ylabel('Count');
        grid on;
    end
end

% Load data
data = readtable("S&P 500 Dati Storici.csv");

prices = data.Ultimo;
prices = strrep(prices, '.', '');
prices = strrep(prices, ',', '.');
prices = str2double(prices);
prices = flip(prices);

log_returns = diff(log(prices));

% Compute the moving average and moving standard deviation of returns
windowSize = 30; % 30 days: medium term and should filter out noise
movingAvg = movmean(log_returns, windowSize);
movingStd = movstd(log_returns, windowSize);

figure('Name', 'S&P 500 Analysis', 'Position', [100 100 1200 500]); 

% Historical Prices
subplot(1, 2, 1);
plot(prices);
title('Historical S&P 500 Prices');
xlabel('Days');
ylabel('Closing Price (USD)');
grid on;

% Daily Log Returns, Moving Average and Moving Standard Deviation
subplot(1, 2, 2);
hold on;
plot(log_returns, 'b'); 
plot(movingAvg, 'r', 'LineWidth', 2); 
plot(movingStd, 'g', 'LineWidth', 2); 
hold off;
title('S&P 500 Daily Log Returns with Moving Average and Standard Deviation');
xlabel('Days');
ylabel('Log Return');
legend({'Daily Log Returns', 'Moving Average', 'Moving Standard Deviation'}, 'Location', 'best'); 
grid on;

n_iter = 1500000;
sigma_p = 1.3*[3.5e-5, 1e-6, 3.5e-4, 3.5e-4];

[samples, logpost_vals] = metropolis_hastings(log_returns, n_iter, sigma_p);

burn_in = 150000;

param_names = {'\mu', '\omega', '\alpha', '\beta'};
plot_mcmc_diagnostics(samples, burn_in, param_names);

samples_post = samples(burn_in+1:end, :);

% Bayes estimates with Monte Carlo integration
mu_est     = mean(samples_post(:, 1));
omega_est  = mean(samples_post(:, 2));
alpha_est  = mean(samples_post(:, 3));
beta_est   = mean(samples_post(:, 4));

bayes_means = [mu_est, omega_est, alpha_est, beta_est];
fprintf('\nBayes estimates with Monte Carlo integration:\n');
fprintf('mu     = %.6f\n', mu_est);
fprintf('omega  = %.6e\n', omega_est);
fprintf('alpha  = %.4f\n', alpha_est);
fprintf('beta   = %.4f\n', beta_est);

% Maximum Likelihood estimates for comparison between estimates
neg_log_likelihood = @(theta) -compute_logposterior_garch(theta, log_returns, true);
[mle_params, ~] = fminsearch(neg_log_likelihood, [0, 0.003, 0.2, 0.7]);

figure('Name', 'Posterior Distributions with Estimates', 'Position', [100, 100, 1000, 800]);
for i = 1:4
    subplot(2,2,i);
    histogram(samples_post(:, i), 60, 'FaceColor', [0 0 0.5], 'EdgeColor', 'none');
    hold on;
    h1 = xline(bayes_means(i), 'r', 'LineWidth', 2, 'DisplayName', 'Bayes Est');
    h2 = xline(mle_params(i), 'g--', 'LineWidth', 2, 'DisplayName', 'MLE');
    hold off;
    title(['Posterior Distribution of ', param_names{i}]);
    xlabel(param_names{i});
    ylabel('Frequency');
    legend([h1, h2], 'Location', 'best'); 
    grid on;
end