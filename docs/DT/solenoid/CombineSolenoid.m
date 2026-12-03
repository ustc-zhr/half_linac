%% 将存在重叠的若干个螺线管.T7文件结合为一个.T7文件
close all; clear all; clc
tic
%% 数据读取
% short solenoid
data1 = importdata('SHORT3.T7');%
r1 = linspace(data1(1,1),data1(1,2),1+data1(1,3));%
z1 = linspace(data1(2,1),data1(2,2),1+data1(2,3));%
Br1 = reshape(data1(3:size(data1,1),1),length(r1),length(z1))/max(data1(2+1:length(r1):2+length(r1)*length(z1),2));
Bz1 = reshape(data1(3:size(data1,1),2),length(r1),length(z1))/max(data1(2+1:length(r1):2+length(r1)*length(z1),2));
% figure;subplot(2,2,1);mesh(z1,r1,Bz1);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_z')
% subplot(2,2,2);mesh(z1,r1,Br1);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_r')
% middle solenoid
data2 = importdata('MIDDLE3.T7');%
r2 = linspace(data2(1,1),data2(1,2),1+data2(1,3));%
z2 = linspace(data2(2,1),data2(2,2),1+data2(2,3));%
Br2 = reshape(data2(3:size(data2,1),1),length(r2),length(z2))/max(data2(2+1:length(r2):2+length(r2)*length(z2),2));
Bz2 = reshape(data2(3:size(data2,1),2),length(r2),length(z2))/max(data2(2+1:length(r2):2+length(r2)*length(z2),2));
% subplot(2,2,3);mesh(z2,r2,Bz2);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_z')
% subplot(2,2,4);mesh(z2,r2,Br2);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_r')
% data3 = importdata('SHORT-1.T7');%
data3 = importdata('SHORT3.T7');%
r3 = linspace(data3(1,1),data3(1,2),1+data3(1,3));%
z3 = linspace(data3(2,1),data3(2,2),1+data3(2,3));%
Br3 = reshape(data3(3:size(data3,1),1),length(r3),length(z3))/max(data3(2+1:length(r3):2+length(r3)*length(z3),2));
Bz3 = reshape(data3(3:size(data3,1),2),length(r3),length(z3))/max(data3(2+1:length(r3):2+length(r3)*length(z3),2));
% figure;subplot(2,2,1);mesh(z1,r1,Bz1);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_z')
% subplot(2,2,2);mesh(z1,r1,Br1);view(2);xlabel('z (cm)');ylabel('r (cm)');title('B_r')
% return
%%
% new mesh 网格精度要小于等于位置精度
r0 = (0:(r1(2)-r1(1)):1.5);
nz = floor((500+10)/(z1(2)-z1(1)))+1;
z0 = linspace(-10,500,nz);

% input = [372.346931569221	402.840361707253	731.760847249896	800	35	86	126.064796448412	324.648984022501];%f134firstsol6cm.1
% input = [353	448.657044415410	696.958014249348	500	39.9000000000000	92.6276247872731	132.520471681982	333.800000000000];%data311t.2
% input = [351.746815697839	497.312595631697	699.916441821145	789.467232481518	39.8476530740564	91.4501529050836	131.080495223717	325.747058899195];%data311tt.4
% input = [351.746815697839	497.312595631697	699.916441821145	789.467232481518	43	91.4501529050836	131.080495223717	325.747058899195];%data311tt.4plus
% input = [375	497.312595631697	699.916441821145	789.467232481518	40	91.4501529050836	131.080495223717	325.747058899195];%data311tt4originsol
% input = [353.366691232636	483.019197544281	704.847094444118	731.770537470340	40	91.4402842855717	131.020661178426	325.532138938863];%data311tt.1
% input = [370	497.312595631697	699.916441821145	789.467232481518	40	91.4501529050836	131.080495223717	325.747058899195];%data311tt4originsol1
input = [390 430 680 790 40 92 131 324];%

input = roundn(input,-2);%保留两位小数


Sscale1  = input(1);%393
Sscale2  = input(2);%393
Mscale1  = input(3);%580
Mscale2  = input(4);%740
Mscale3  = Mscale2;%740
Scenter1 = input(5);%34;
Scenter2 = input(6);%87;
Mcenter1 = input(7);%126;
Mcenter2 = input(8);%319;
Mcenter3 = Mcenter2+41;%360;
% field distribution in new mesh
% pos1_i = find(z0==(z1(1)+Scenter1));
% pos1_e = find(z0==(z1(length(z1))+Scenter1));
pos1_i = find(abs((z0-z3(1)-Scenter1))==min(abs(z0-z3(1)-Scenter1)));
pos1_e = find(abs((z0-z3(length(z3))-Scenter1))==min(abs(z0-z3(length(z3))-Scenter1)));
Bz1_center1 = Sscale1*[zeros(length(r3),pos1_i-1) Bz3 zeros(length(r3),(length(z0)-pos1_e))]; 
Br1_center1 = Sscale1*[zeros(length(r3),pos1_i-1) Br3 zeros(length(r3),(length(z0)-pos1_e))]; 

% pos1_i = find(z0==(z1(1)+Scenter2));
% pos1_e = find(z0==(z1(length(z1))+Scenter2));
pos1_i = find(abs((z0-z1(1)-Scenter2))==min(abs(z0-z1(1)-Scenter2)));
pos1_e = find(abs((z0-z1(length(z1))-Scenter2))==min(abs(z0-z1(length(z1))-Scenter2)));
Bz1_center2 = Sscale2*[zeros(length(r1),pos1_i-1) Bz1 zeros(length(r1),(length(z0)-pos1_e))]; 
Br1_center2 = Sscale2*[zeros(length(r1),pos1_i-1) Br1 zeros(length(r1),(length(z0)-pos1_e))]; 

% pos1_i = find(z0==(z2(1)+Mcenter1));
% pos1_e = find(z0==(z2(length(z2))+Mcenter1));
pos1_i = find(abs((z0-z2(1)-Mcenter1))==min(abs(z0-z2(1)-Mcenter1)));
pos1_e = find(abs((z0-z2(length(z2))-Mcenter1))==min(abs(z0-z2(length(z2))-Mcenter1)));
Bz2_center1 = Mscale1*[zeros(length(r2),pos1_i-1) Bz2 zeros(length(r2),(length(z0)-pos1_e))]; 
Br2_center1 = Mscale1*[zeros(length(r2),pos1_i-1) Br2 zeros(length(r2),(length(z0)-pos1_e))]; 

% pos1_i = find(z0==(z2(1)+Mcenter2));
% pos1_e = find(z0==(z2(length(z2))+Mcenter2));
pos1_i = find(abs((z0-z2(1)-Mcenter2))==min(abs(z0-z2(1)-Mcenter2)));
pos1_e = find(abs((z0-z2(length(z2))-Mcenter2))==min(abs(z0-z2(length(z2))-Mcenter2)));
Bz2_center2 = Mscale2*[zeros(length(r2),pos1_i-1) Bz2 zeros(length(r2),(length(z0)-pos1_e))]; 
Br2_center2 = Mscale2*[zeros(length(r2),pos1_i-1) Br2 zeros(length(r2),(length(z0)-pos1_e))];

% pos1_i = find(z0==(z2(1)+Mcenter3));
% pos1_e = find(z0==(z2(length(z2))+Mcenter3));
pos1_i = find(abs((z0-z2(1)-Mcenter3))==min(abs(z0-z2(1)-Mcenter3)));
pos1_e = find(abs((z0-z2(length(z2))-Mcenter3))==min(abs(z0-z2(length(z2))-Mcenter3)));
Bz2_center3 = Mscale3*[zeros(length(r2),pos1_i-1) Bz2 zeros(length(r2),(length(z0)-pos1_e))]; 
Br2_center3 = Mscale3*[zeros(length(r2),pos1_i-1) Br2 zeros(length(r2),(length(z0)-pos1_e))];

% combine all field
Bz_com = Bz1_center1 + Bz1_center2 + Bz2_center1 + Bz2_center2 + Bz2_center3;%
Br_com = Br1_center1 + Br1_center2 + Br2_center1 + Br2_center2 + Br2_center3;%
figure()
plot(z0,Bz_com(1,:),'linewidth',1.5);xlabel('z (cm)');ylabel('Bz (Gauss)')
set(gca,'fontname','arial','fontsize',14,'linewidth',1.5)
xlim([0 500])

%%%%%将coil生成磁场作比较
% hold on
% data = importdata('BFIELD4ref2.TBL');%cm Gauss
% z = data(:,1);%
% Bfield = data(:,2:size(data,2));%
% plot(z,Bfield(:,1),'linewidth',1.5,'linestyle','--')%for check
% xlabel('z (cm)');ylabel('Bz (Gauss)')
% legend('opt(T7)','origin(coil)')
%%%%%
%% output to .T7
index_output = 1;%0 for nonoutput 1 for output 
outputfile = 'SOLENOID.T7';
if index_output
    dataout_i1 = [min(r0) max(r0) length(r0)-1];
    dataout_i2 = [min(z0) max(z0) length(z0)-1];
    dataout = [reshape(Br_com,length(r0)*length(z0),1) reshape(Bz_com,length(r0)*length(z0),1)];
    fid = fopen(outputfile,'w');
    frewind(fid)
    fprintf(fid,'%1.1f %1.1f ',dataout_i1(1,1),dataout_i1(1,2));
    fprintf(fid,'%i\n',dataout_i1(1,3));
    fprintf(fid,'%1.2f %1.2f ',dataout_i2(1,1),dataout_i2(1,2));
    fprintf(fid,'%i\n',dataout_i2(1,3));
%     for i = 1:length(r0)*length(z0)
%         fprintf(fid,'  %1.8f      ',dataout(i,:));
%         fprintf(fid,'\n');
%     end
    %field data
    save(outputfile,'dataout','-ascii','-append')
    fclose(fid);
end
toc


