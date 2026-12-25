% File: OOC_ARL_Logistic_Profile_T2_2of3.m
%
% Purpose:
% Estimate the out-of-control run length features of the 2-of-3 based T^2  chart for logistic regression profiles.


% Inputs:
%   n       - Number of design points within each profile.
%   m       - Number of binomial response observations at each design point.
%   X       - Design matrix
%   x       - Vector of explanatory-variable values used in glmfit.
%   beta0in - In-control intercept.
%   beta1in - In-control slope.
%   delta1  - Shift magnitude in the intercept.
%   delta2  - Shift magnitude the slope.
%   UCL     - Upper control limit of the 2-of-3 T^2 chart.
%   Nsim    - Number of Monte Carlo simulation runs.
%
% Outputs:
%   ARL  - Estimated average run length.
%   SDRL - Estimated standard deviation of the run length.
%   MRL  - Estimated median run length.
%

% =========================================================================
tic
clear all
clc

%% Simulation and profile settings

n = 9;
m=100;
N=m*ones(n,1);
Nsim=20000;         
X=[1 log(0.1);1 log(0.2);1 log(0.3);1 log(0.4);1 log(0.5);1 log(0.6);1 log(0.7);1 log(0.8);1 log(0.9)];
x=[log(0.1);log(0.2);log(0.3);log(0.4);log(0.5);log(0.6);log(0.7);log(0.8);log(0.9)];
beta0in=3;
beta1in=2;
betain=[beta0in beta1in]';
delta1=0;
delta2=0;
beta0out=3+delta1*0.1803;
beta1out=2+delta2*0.1435;
UCL=5.3305;
for kk=1:n
    paiin(kk)=(exp(beta0in*X(kk,1)+beta1in*X(kk,2)))/(1+exp(beta0in*X(kk,1)+beta1in*X(kk,2)));
    Diag(kk)=m*paiin(kk)*(1-paiin(kk));
end

W=diag(Diag);       % Weight matrix
Sigma=inv(X'*W*X);  % Covariance matrix of the estimated regression coefficients

for i=1:10000
    i
    
    rl(i)=0;
    T2(i)=0;
    t=0;
    a1=0;
    
    while (a1<2)
        rl(i)=rl(i)+1;
        t=t+1;
        
        for k=1:n;
            paiout(k)=(exp(beta0out*X(k,1)+beta1out*X(k,2)))/(1+exp(beta0out*X(k,1)+beta1out*X(k,2)));
            y(k,:)=random('bino',m,paiout(k));
        end
        
        betahad=glmfit(x,[y N],'binomial','link','logit');
        T2(t)=(betahad-betain)'*inv(Sigma)*(betahad-betain);
        
        if (T2(t)>UCL)
            a1=a1+1;
        elseif (a1==1) && (t>=3) && (T2(t-2)<=UCL)
            a1=0;
        end
        
    end
end

%% Run-length summary statistics

ARL=mean(rl)';
SDRL=std(rl);
MRL=median(rl);
toc