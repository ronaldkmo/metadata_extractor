function [ ResultVector ] = getSpectralMeasure( inAnFilePath )
%GETSPECTRALMEASURE Summary of this function goes here
%   Detailed explanation goes here

addpath('C:\Users\cscjchau\Dropbox\research\matlab-scripts\emotion_correlation');

%inAnFilePath

[header, data] = anread(inAnFilePath);

frame_time = 0.55/381;
r = rms(data.ampl'); %% RMS amp of each frame
rh = rms(data.ampl); %% RMS amp of each harmonic

i = size(r,2);
i = i - ceil(0.3/frame_time);
% while r(i)<10
%     i = i-1;
% end

rn = r(1:i) ./ max(r);      %% r normalized with max = 1
rn_rev = (1 - rn) .^ 2;            %% anti-weighting

spectral_matrix=data.ampl(1:i,:);
[no_frame, no_har] = size(spectral_matrix);
frame_no = no_frame;

db_ampl = zeros(no_frame, no_har);
db_ampl = 20 .* log10(spectral_matrix);
r_db = rms(db_ampl');

ResultVector = zeros(1,24); % 24 result entries

% Spectral Centroid
centroid_weight = zeros(no_frame,no_har);
for j=1:no_frame
    centroid_weight(j,:) = 1:no_har;
end

spectral_centroid_vector = sum((centroid_weight .* spectral_matrix), 2) ./ sum(spectral_matrix,2);
spectral_centroid_vector(isnan(spectral_centroid_vector)) = 0;
spectral_centroid_vector(isinf(spectral_centroid_vector)) = 0;
spectral_centroid_vector;
%plot([1:size(spectral_centroid_vector,1)],spectral_centroid_vector)

% Peak Spectral Centroid
%ResultVector(1,1) = max(spectral_centroid_vector);

mean_sc = mean(spectral_centroid_vector);

% Average Spectral Centroid
ResultVector(1,4) = mean_sc;

% Spectral centroid deviation
for i=1:no_frame
    spectral_centroid_deviation = spectral_centroid_vector(i) - mean_sc;
end
scd = rmsB(spectral_centroid_deviation);
%ResultVector(1,2s) = scd;

% Average Spectral Centroid (amplitude-weighted)
spectral_centroid_vector_damped = spectral_centroid_vector .* rn';
centroid_aw = sum(spectral_centroid_vector_damped) / sum(rn);
%ResultVector(1,5) = mean(spectral_centroid_vector_damped);
ResultVector(1,5) = centroid_aw;

spectral_centroid_vector_damped_rev = spectral_centroid_vector .* rn_rev';
centroid_awr = sum(spectral_centroid_vector_damped_rev) / sum(rn_rev);
%ResultVector(1,5) = mean(spectral_centroid_vector_damped);
ResultVector(1,26) = centroid_awr;

% Spectral Variation
numer = sum(spectral_matrix(1:no_frame-1,:) .* spectral_matrix(2:no_frame,:),2);
denom = rmsB(spectral_matrix(1:no_frame-1,:)) .* rmsB(spectral_matrix(2:no_frame,:));
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0;

%ResultVector(1,16) = sum ( dividend )./ no_frame;

% Spectral Variation (amplitude-weighted)
dividend_damped = dividend .* rn(1:no_frame-1)';
%ResultVector(1,17) = sum ( dividend_damped )./ no_frame;
%ResultVector(1,17) = sum ( dividend_damped )./ sum(rn(1:no_frame-1));

% Flux (NCD)
ResultVector(1,18) = (sum((spectral_centroid_vector - mean(spectral_centroid_vector)) .^ 2) / no_frame) .^ 0.5;

% Flux (NCD) (damped)
%ResultVector(1,19) = (sum((spectral_centroid_vector_damped - mean(spectral_centroid_vector_damped)) .^ 2) / no_frame) .^ 0.5;
%ResultVector(1,19) = (sum(((spectral_centroid_vector - mean(spectral_centroid_vector)).^2).*rn') / sum(rn)) .^ 0.5;
ResultVector(1,19) = (sum((spectral_centroid_vector_damped - mean(centroid_aw)) .^ 2) / no_frame) .^ 0.5;
ResultVector(1,27) = (sum((spectral_centroid_vector_damped_rev - mean(centroid_awr)) .^ 2) / no_frame) .^ 0.5;

% Spectral Incoherence
A_rms = rmsB(spectral_matrix);
A_bar = mean(spectral_matrix);
A_delta = zeros(no_frame,no_har);
for j=1:no_frame
    for k=1:no_har
        A_delta(j,k) = (A_rms(j) * A_bar(k)) / sqrt(sum(A_bar .^ 2));
    end
end

ResultVector(1,8) = (sum(sum((spectral_matrix - A_delta) .^ 2)) ./ sum(A_rms .^ 2) ) .^ 0.5;

% Spectral Incoherence (damped)
A_rms = rmsB(spectral_matrix);
A_bar = mean(spectral_matrix);
A_delta = zeros(no_frame,no_har);
for j=1:no_frame
    for k=1:no_har
        A_delta(j,k) = (A_rms(j) * A_bar(k)) / sqrt(sum(A_bar .^ 2));
%        A_delta(j,k) = A_delta(j,k) * rn(j); %% damping
    end
end

difference = (spectral_matrix - A_delta).^2;
for j=1:no_har
    difference(:,j) = difference(:,j) .* rn';
end
%ResultVector(1,9) = (sum(sum((spectral_matrix - A_delta).^2)) ./ sum(A_rms .^ 2) ) .^ 0.5;
ResultVector(1,9) = (sum(sum(difference)) ./ sum((A_rms.*rn') .^ 2) ) .^ 0.5;

difference = (spectral_matrix - A_delta).^2;
for j=1:no_har
    difference(:,j) = difference(:,j) .* rn_rev';
end
%ResultVector(1,9) = (sum(sum((spectral_matrix - A_delta).^2)) ./ sum(A_rms .^ 2) ) .^ 0.5;
ResultVector(1,28) = (sum(sum(difference)) ./ sum((A_rms.*rn_rev') .^ 2) ) .^ 0.5;

% Spectral Irregularity (Formula)
Ak = spectral_matrix(:,2:no_har-1);
Akm1 = spectral_matrix(:,1:no_har-2);
Akp1 = spectral_matrix(:,3:no_har);

numer = sum( Ak .* abs(Ak - (Akm1 + Ak + Akp1) ./3) ,2);
denom = rmsB(spectral_matrix) .* sum(Ak, 2);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0;    

%ResultVector(1,10) =sum(dividend) ./ no_frame;

% Spectral Irregularity (Formula) (damped)
dividend_damped = dividend .* rn'; %% damping
%ResultVector(1,11) =sum(dividend_damped) ./ no_frame;


% Spectral Irregularity (Horner's Program)
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-2);
origp1 = orig(3:end);
aorig = orig(2:end-1);
sorig = (aorig + origm1 + origp1) ./ 3;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,12) =dividend;

%%% Spectral Irregularity (Horner's Program) AW
%orig = mean(spectral_matrix);
spectral_matrix_new = zeros(no_frame, no_har);
for i=1:no_har
    spectral_matrix_new(:,i) = spectral_matrix(:,i) .* rn';
end
orig = mean(spectral_matrix_new);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-2);
origp1 = orig(3:end);
aorig = orig(2:end-1);
sorig = (aorig + origm1 + origp1) ./ 3;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,13) =dividend;

%%% AW-rev
spectral_matrix_new = zeros(no_frame, no_har);
for i=1:no_har
    spectral_matrix_new(:,i) = spectral_matrix(:,i) .* rn_rev';
end
orig = mean(spectral_matrix_new);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-2);
origp1 = orig(3:end);
aorig = orig(2:end-1);
sorig = (aorig + origm1 + origp1) ./ 3;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,29) =dividend;

% Median Spectral Centroid
%ResultVector(1,13) =median(spectral_centroid_vector);
% Median Spectral Centroid (damped)
%ResultVector(1,14) =median(spectral_centroid_vector_damped);


% Spectral Irregularity (Horner's Program) [k-1,k]
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-1);
aorig = orig(2:end);
sorig = (aorig + origm1) ./ 2;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

%ResultVector(1,15) =dividend;

% Spectral Irregularity (Horner's Program) [k,k+1]
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origp1 = orig(2:end);
aorig = orig(1:end-1);
sorig = (aorig + origp1) ./ 2;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

%ResultVector(1,16) =dividend;

% Spectral Irregularity (Horner's Program) [k-1, k ,k+1, k+2]
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-3);
origp1 = orig(3:end-1);
origp2 = orig(4:end);
aorig = orig(2:end-2);
sorig = (aorig + origm1 + origp1 + origp2) ./ 4;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

%ResultVector(1,17) =dividend;

%even_odd ratio
index = [1:size(spectral_matrix,2)];
even_sum = mean(mean(spectral_matrix(:,index(mod(index,2)==0))));
odd_sum = mean(mean(spectral_matrix(:,index(mod(index,2)~=0))));
%even_sum = rmsB(rmsB(spectral_matrix(:,index(mod(index,2)==0)))');
%odd_sum = rmsB(rmsB(spectral_matrix(:,index(mod(index,2)~=0)))');
dividend = even_sum ./ odd_sum;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,20) =dividend;

%even_odd ratio (AW)
index = [1:size(spectral_matrix,2)];
even = mean(spectral_matrix(:,index(mod(index,2)==0))');
odd = mean(spectral_matrix(:,index(mod(index,2)~=0))');
%even = rms(spectral_matrix(:,index(mod(index,2)==0))');
%odd = rms(spectral_matrix(:,index(mod(index,2)~=0))');
even_sum = sum(even .* rn) / sum(rn);
odd_sum = sum(odd .* rn) / sum(rn);
dividend = even_sum ./ odd_sum;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,21) =dividend;

%even_odd ratio (AW-rev)
index = [1:size(spectral_matrix,2)];
even = mean(spectral_matrix(:,index(mod(index,2)==0))');
odd = mean(spectral_matrix(:,index(mod(index,2)~=0))');
%even = rms(spectral_matrix(:,index(mod(index,2)==0))');
%odd = rms(spectral_matrix(:,index(mod(index,2)~=0))');
even_sum = sum(even .* rn_rev) / sum(rn_rev);
odd_sum = sum(odd .* rn_rev) / sum(rn_rev);
dividend = even_sum ./ odd_sum;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,30) =dividend;

%% Attack time
frame_time = 0.55/381;
r = rms(spectral_matrix');
[m, i] = max(r);
attack = i * frame_time;
peak_i = i;

% peak_i
% attack
% 
% r_tone = rms(r_db)
% i2 = 1;
% while r_db(i2) < r_tone
%     i2 = i2 + 1;
% end
% peak_i2 = i2
% attack2 = i2 * frame_time

ResultVector(1,1) = attack;

%%% Attack slope
dattack = zeros(1, peak_i);
for i=2:peak_i
    dattack(i) = r(i) - r(i-1);
end
%ResultVector(1,17) = (mean(dattack));

attack_i = peak_i;
for i=1:peak_i-10
    %%% if local maximum
    if dattack(i)<0 && mean(dattack(i:i+9))<0
        attack_i = i;
        break
    end
end
attack = attack_i * frame_time;
%%% new attack time log
ResultVector(1,1) = attack;
ResultVector(1,16) = log10(attack);
dattack = zeros(1, attack_i);
for i=2:peak_i
    dattack(i) = r(i) - r(i-1);
end
%%% new attack slope
ResultVector(1,17) = log10(mean(dattack));

%% Decay ratio
i = size(r,2);
release_i = i - floor(0.05/frame_time);
decay_rate = r(release_i)/r(peak_i); %%% 1 -
ResultVector(1,2) = decay_rate;

%% Average decay slope
decay_length = release_i - peak_i + 1;
if (decay_length < 0)
    decay_length = 0;
end
if (decay_length>0)
    ddecay = zeros(1,decay_length);
    thres = 0; %max(r) * 0.005;
    s = peak_i + 1;
    e = peak_i + decay_length;
    if e+2 > no_frame
        e = no_frame-2
    end
    for i=s:e
        ii = i - peak_i;
        if ( r(i+2)<thres && r(i+1)<thres )
            break
        end
        ddecay(ii) = r(i) - r(i-1);
    end
    ddecay_nonzero = ddecay(1:ii); % .* rn(1:ii);
    ResultVector(1,3) = mean(ddecay_nonzero); %sum(ddecay_nonzero) / sum(rn(1:ii));  
else
    ResultVector(1,3) = 0;
end

%% peak spectral features
window_size = round(0.05/frame_time);
peak_s = peak_i - floor(window_size/2);
peak_e = peak_s + window_size -1;
if (peak_s)<1
    peak_s = 1;
end
if (peak_e)>no_frame
    peak_e = no_frame;
end
if (peak_e < peak_s+window_size)
    window_size = peak_e-peak_s+1;
end
no_frame = window_size;
spectral_matrix = spectral_matrix(peak_s:peak_e, :);

% Spectral Centroid (at peak)
centroid_weight = zeros(no_frame,no_har);
for j=1:no_frame
    centroid_weight(j,:) = 1:no_har;
end

spectral_centroid_vector = sum((centroid_weight .* spectral_matrix), 2) ./ sum(spectral_matrix,2);
spectral_centroid_vector(isnan(spectral_centroid_vector)) = 0;
spectral_centroid_vector(isinf(spectral_centroid_vector)) = 0;
spectral_centroid_vector;
%plot([1:size(spectral_centroid_vector,1)],spectral_centroid_vector)

mean_sc = mean(spectral_centroid_vector);
% Average Spectral Centroid
ResultVector(1,6) = mean_sc;

% Spectral centroid deviation (peak)
for i=1:no_frame
    spectral_centroid_deviation = spectral_centroid_vector(i) - mean_sc;
end
scd = rmsB(spectral_centroid_deviation);
%ResultVector(1,23) = scd;

% Average Spectral Centroid (damped)
%ResultVector(1,24) = mean(spectral_centroid_vector_damped(peak_s:peak_e));

% Spectral Incoherence (at peak)
A_rms = rmsB(spectral_matrix);
A_bar = mean(spectral_matrix);
A_delta = zeros(no_frame,no_har);
for j=1:no_frame
    for k=1:no_har
        A_delta(j,k) = (A_rms(j) * A_bar(k)) / sqrt(sum(A_bar .^ 2));
    end
end

ResultVector(1,10) = (sum(sum((spectral_matrix - A_delta) .^ 2)) ./ sum(A_rms .^ 2) ) .^ 0.5;

% Spectral Irregularity (Horner's Program) (at peak)
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-2);
origp1 = orig(3:end);
aorig = orig(2:end-1);
sorig = (aorig + origm1 + origp1) ./ 3;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,14) =dividend;

%even_odd ratio (at peak)
index = [1:size(spectral_matrix,2)];
even_sum = mean(mean(spectral_matrix(:,index(mod(index,2)==0))));
odd_sum = mean(mean(spectral_matrix(:,index(mod(index,2)~=0))));
dividend = even_sum ./ odd_sum;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,22) =dividend;

%% release spectral features
window_size = floor(0.05/frame_time);
release_s = release_i - floor(window_size/2);
release_e = release_s + window_size -1;
if (release_e > frame_no)
    release_e = frame_no;
end
if (release_e - release_s < window_size-1)
    window_size = release_e - release_s +1;
end
no_frame = window_size;
spectral_matrix = data.ampl(release_s:release_e, :);

% Spectral Centroid (at release)
centroid_weight = zeros(no_frame,no_har);
for j=1:no_frame
    centroid_weight(j,:) = 1:no_har;
end

spectral_centroid_vector = sum((centroid_weight .* spectral_matrix), 2) ./ sum(spectral_matrix,2);
spectral_centroid_vector(isnan(spectral_centroid_vector)) = 0;
spectral_centroid_vector(isinf(spectral_centroid_vector)) = 0;
spectral_centroid_vector;
%plot([1:size(spectral_centroid_vector,1)],spectral_centroid_vector)

mean_sc = mean(spectral_centroid_vector);
% Average Spectral Centroid
ResultVector(1,7) = mean_sc;

% Spectral centroid deviation (peak)
for i=1:no_frame
    spectral_centroid_deviation = spectral_centroid_vector(i) - mean_sc;
end
scd = rmsB(spectral_centroid_deviation);
%ResultVector(1,29) = scd;

% Spectral Incoherence
A_rms = rmsB(spectral_matrix);
A_bar = mean(spectral_matrix);
A_delta = zeros(no_frame,no_har);
for j=1:no_frame
    for k=1:no_har
        A_delta(j,k) = (A_rms(j) * A_bar(k)) / sqrt(sum(A_bar .^ 2));
    end
end

ResultVector(1,11) = (sum(sum((spectral_matrix - A_delta) .^ 2)) ./ sum(A_rms .^ 2) ) .^ 0.5;

% Spectral Irregularity (Horner's Program) (at release)
orig = mean(spectral_matrix);
Arms = sqrt(sum(orig .* orig));
origm1 = orig(1:end-2);
origp1 = orig(3:end);
aorig = orig(2:end-1);
sorig = (aorig + origm1 + origp1) ./ 3;

numer = sum(sorig .* abs(aorig - sorig));
denom = sum(sorig .* Arms);
dividend = numer ./ denom;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,15) =dividend;

%even_odd ratio (at release)
index = [1:size(spectral_matrix,2)];
even_sum = mean(mean(spectral_matrix(:,index(mod(index,2)==0))));
odd_sum = mean(mean(spectral_matrix(:,index(mod(index,2)~=0))));
dividend = even_sum ./ odd_sum;
dividend(isnan(dividend)) = 0;
dividend(isinf(dividend)) = 0; 

ResultVector(1,23) =dividend;


% Purity (# harmonics with RMS amp > 10% amp(f0))
amp_f0_thres = rh(1) * 0.05;

%count = sum(rh > amp_f0_thres);
har_max = 0;
har_min = no_har;
count = 0;
for j=1:no_har
    if rh(j) > amp_f0_thres
        count = count + 1;
        if j > har_max
            har_max = j;
        end
        if j < har_min
            har_min = j;
        end
    end
end

%ResultVector(1,33) = count;
bandwidth = har_max - har_min + 1;
%ResultVector(1,34) = bandwidth; %bandwidth
%ResultVector(1,23) = count/bandwidth; %density

%%% Amplitude-weighted
density_f = zeros(1, frame_no);
%top_har = 1;
[max_rh,top_har] = max(rh);

for i=1:frame_no
    count = 0;
    bandwidth = 0;
    har_max = 0;
    har_min = no_har;
    for j=1:no_har
        if data.ampl(i,j) >= data.ampl(i, top_har) * 0.05
            count = count + 1;
            if j > har_max
                har_max = j;
            end
            if j < har_min
                har_min = j;
            end
        end
    end
    bandwidth = har_max - har_min + 1;
    density_f(i) = count / bandwidth;
end
density_aw = density_f .* rn;
density_awr = density_f .* rn_rev;
ResultVector(1,24) = mean(density_f);
ResultVector(1,25) = sum(density_aw)./sum(rn); %mean(density_f);    
ResultVector(1,31) = sum(density_awr)./sum(rn_rev); %mean(density_f);    


%%% Mean RMS amplitude
%ResultVector(1,24) = mean(rn);


% Ratio of amp(f0):mean amp of important harmonics
% Ratio of amp(f0:f1)
%ResultVector(1,34) = rh(1)/rh(2);

% Purity at peak
% rh_peak = zeros(1,no_har);
% for j=1:no_har
%     rh_peak(j) = rms(data.ampl(peak_s:peak_e, j));
% end
% count = sum(rh_peak > amp_f0_thres);
% ResultVector(1,31) = 1/count;

% Decay slope after attack
window_size = round(0.05/frame_time);
attack_loss = zeros(1,no_har);
attack_loss_har = zeros(1,no_har);
for j=1:no_har
    amp_attack = mean(data.ampl(1:10, j));
    amp_peak = mean(data.ampl(peak_s:peak_e, j));
    attack_loss(j) = (amp_attack - amp_peak)/amp_attack;
    attack_loss_har(j) = (amp_attack - amp_peak) / rh(1);
    if (amp_peak < rh(1) * 0.005) || (attack_loss(j)<0)
        attack_loss(j) = 0;
        attack_loss_har(j) = 0;
    end
end
%ResultVector(1,35) = mean(nonzeros(attack_loss));
%ResultVector(1,36) = mean(nonzeros(attack_loss_har));

% Number of significant harmonics before attack
count_har = zeros(1,5);
for i=1:5
    %count_har(i) = sum(data.ampl(i,:) > data.ampl(i,1))
    thres = data.ampl(i,1) * 0.01;
    for j=1:no_har
        if (data.ampl(i,j) > thres)
            count_har(i) = count_har(i) + 1;
        end
    end
end

count_har_peak = zeros(1,window_size);
for i=peak_s:peak_e
    %count_har(i) = sum(data.ampl(i,:) > data.ampl(i,1))
    thres = data.ampl(i,1) * 0.01;
    for j=1:no_har
        if (data.ampl(i,j) > thres)
            count_har_peak(i-peak_s+1) = count_har_peak(i-peak_s+1) + 1;
        end
    end
end

%ResultVector(1,37) = mean(count_har) / mean(count_har_peak);

% % Diff in PSD
% wavfile = strrep(inAnFilePath, '.an', '.wav');
% [x,Fs] = audioread(wavfile);
% attack_frame = floor(attack * Fs);
% x1 = x(1:2205);
% x2 = x(attack_frame:attack_frame+2205);
% [pxx1,f] = pwelch(x1,1024,512,1024,Fs);
% [pxx2,f] = pwelch(x2,1024,512,1024,Fs);
% m = mean(pxx1-pxx2);
% %ResultVector(1,36) = m; % pwelch
% 
% pxx1 = periodogram(x1, hamming(length(x1)));
% pxx2 = periodogram(x2, hamming(length(x2)));
% m = mean(pxx1-pxx2);
% %ResultVector(1,37) = m; % periodogram
% 
% N = length(x1);
% xdft = fft(x1);
% xdft = xdft(1:N/2+1);
% %psdx1 = (1/(Fs*N)).*abs(xdft);
% psdx1 = abs(xdft);
% psdx1(2:end-1) = 2*psdx1(2:end-1);
% 
% N = length(x2);
% xdft = fft(x2);
% xdft = xdft(1:N/2+1);
% %psdx2 = (1/(Fs*N)).*abs(xdft);
% psdx2 = abs(xdft);
% psdx2(2:end-1) = 2*psdx2(2:end-1);
% mfft =  mean(psdx1-psdx2(1:end-1));
% %ResultVector(1,38) = mfft;
% 
% 
% % Diff in amplitude
% Y1 = fft(x(1:2205), 1024);
% Y2 = fft(x(attack_frame:attack_frame+2205), 1024);
% amp1 = abs(Y1(1:512));
% amp2 = abs(Y2(1:512));
% pow1 = amp1 .^ 2;
% pow2 = amp2 .^ 2;
% m = mean(pow1-pow2);
% %ResultVector(1,37) = m; % amp of FFT
% 
% % Diff in mean amp
% frame_start = floor(0.05/frame_time);
% amp_start = mean(data.ampl(1:frame_start, :));
% amp_peak = mean(data.ampl(peak_s:peak_e, :));
% m = mean(amp_start - amp_peak);
% %ResultVector(1,37) = m;

%%% Freq deviation
f = zeros(1, no_har);
f0 = 311.1; %%% Ben's f0
for i=1:no_har
    d = data.freq(1:size(r,2),i) / (f0 * i);
    f(i) = sum(d .* r') / sum(r');
end
ff = sum(f .* rh) / sum(rh);
%ResultVector(1,25) = ff;
