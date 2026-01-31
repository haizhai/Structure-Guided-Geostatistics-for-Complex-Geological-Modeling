clc;
clear;

load p;
load d;

p=p/1000;
d=d/1000;
ai=(p.*d);

M=187;  
N=801;   

AI=ai(1:M,1:N);

lnAI=log(AI);



R=zeros(M,N);
for i=2:M
    for j=1:N
        R(i,j)=(AI(i,j)-AI(i-1,j))/(AI(i,j)+AI(i-1,j));
       
    end
end
R(M,:)=R(M-1,:);
dt1=0.002;
nwt1=128;nt1=64;
ww=wave(dt1,nwt1,nt1,M);

for i=1:N
s(:,i)=ww*R(:,i);
[seismic(:,i),NOISE] = addNoise(s(:,i),8);
end

 for i=1:N
f=100;
a=[f f+50];

[seismic(:,i),filterer]=lvbodi(seismic(:,i)',0.001,a);
 end

use_seis = seismic(1:M, 1:N);
use_model = p(1:M, 1:N);

[M,N] = size(use_model);
nt = M;
nx = N;


prior_m = zeros(N*M,1);

well_location =[100,200,300,400,500,600,700];
num_well = length(well_location);

SIM = zeros(M,N);
for i = 1:num_well
    SIM(:,well_location(i)) = use_model(:,well_location(i));
end


[Ix,Iy] = gradient(use_seis);
Ix2 = Ix.^2;
Iy2 = Iy.^2;
Ixy = Ix.*Iy;

sigma_x = 1.8;
sigma_y = 2;
H_x = fspecial('gaussian', [12,12], sigma_x);
H_y = fspecial('gaussian', [12,12], sigma_y);
Ix2_gauss = imfilter(Ix2, H_x, 'replicate');
Iy2_gauss = imfilter(Iy2, H_y, 'replicate');
Ixy_gauss = imfilter(Ixy, H_y, 'replicate');


DD = sparse(2*M*N, M*N);


for i = 1
    for j = 1:nx
        k = i + nt*(j-1);
        DD(2*k-1, k) = -1;
        DD(2*k-1, k+1) = 1;
    end
end
for i = nt
    for j = 1:nx
        k = i + nt*(j-1);
        DD(2*k-1, k-1) = -1;
        DD(2*k-1, k) = 1;
    end
end
for i = 2:nt-1
    for j = 1:nx
        k = i + nt*(j-1);
        DD(2*k-1, k-1) = -0.5;
        DD(2*k-1, k+1) = 0.5;
    end
end
for j = 1
    for i = 1:nt
        k = i + nt*(j-1);
        DD(2*k, k) = -1;
        DD(2*k, k+nt) = 1;
    end
end
for j = nx
    for i = 1:nt
        k = i + nt*(j-1);
        DD(2*k, k-nt) = -1;
        DD(2*k, k) = 1;
    end
end
for j = 2:nx-1
    for i = 1:nt
        k = i + nt*(j-1);
        DD(2*k, k-nt) = -0.5;
        DD(2*k, k+nt) = 0.5;
    end
end

cpa = 7.14;
cp0 = 0;
ap = 10;
Cm = sparse(N*M, N*M);
cp = multi_Cmb(M, cp0, cpa, ap);

for i = 1:N
    for j = 1:N
        if abs(i-j) < 10
            xishu = cp(abs(i-j)+1,1)/cp(1,1);
            Cm((i-1)*M+1:i*M, (j-1)*M+1:j*M) = cp * xishu;
        end
    end
end

V = sparse(M*N, 2*M*N);
for i = 1:M*N
    structure_tensor = [Ix2_gauss(i), Ixy_gauss(i); Ixy_gauss(i), Iy2_gauss(i)];
    [X,E] = eig(structure_tensor);
    [~, index] = sort(diag(E), 'descend');
    X_sort = X(:,index);
    v = X_sort(:,2);
    V(i,2*i-1) = v(2);
    V(i,2*i) =  v(1);
end

G = sparse(num_well*M, M*N);
d = zeros(num_well*M, 1);
GG = diag(ones(M,1));
for i = 1:num_well
    num1 = well_location(i);
    G((i-1)*M+1:i*M, (num1-1)*M+1:num1*M) = GG;
    d((i-1)*M+1:i*M,1) = SIM(:,well_location(i));
end

tic
coeb = 1e-7;
coed = 1e-7;
Ceb = coeb * speye(M*N);
Ced = coed * speye(M*num_well);

B = V * DD;
b = zeros(N*M,1);

LEFT1 = Cm * [B' G'];
CBD11 = B * Cm * B' + Ceb;
CBD12 = B * Cm * G';
CBD21 = CBD12';
CBD22 = G * Cm * G' + Ced;

CBD = [CBD11, CBD12; CBD21, CBD22];
CBD = 0.5 * (CBD + CBD');

RIGHT1 = [b - B * prior_m; d - G * prior_m];

post_m = prior_m + LEFT1 * (CBD\RIGHT1); 

toc


SIM1 = zeros(M,N);
for i = 1:N
    SIM1(:,i) = post_m((i-1)*M+1:i*M,1);
end

SIM2 = imguidedfilter(SIM1,use_seis);



