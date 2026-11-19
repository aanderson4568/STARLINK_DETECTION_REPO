function d2c_check(cs8, times_s)
% Independent check of the Python decoder with MathWorks LTE Toolbox only.
% For each start time: cell search, MIB, then SIB1 (SI-RNTI, DCI 1A, DL-SCH CRC).
% Also saves eNodeBOutput_<t>s.mat (eNodeBOutput int16, sr) for the MathWorks
% "Cell Search, MIB and SIB1 Recovery" example.
%   d2c_check('d2c_20261110_201513.cs8', [0 30 80 100])
fs = 7.68e6;
outdir = fullfile(fileparts(mfilename('fullpath')), '..', 'out', 'starlink', 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end
for t0 = times_s
    fid = fopen(cs8, 'rb');
    fseek(fid, round(2*fs*t0), 'bof');
    raw = fread(fid, round(2*fs*0.08), 'int8=>double');   % 80 ms
    fclose(fid);
    x = complex(raw(1:2:end), raw(2:2:end)) / 128;
    eNodeBOutput = int16(round(x * 32768 / 1.0001)); sr = fs; %#ok<NASGU>
    save(fullfile(outdir, sprintf('eNodeBOutput_%gs.mat', t0)), 'eNodeBOutput', 'sr');
    x = x - mean(x);                                       % HackRF DC offset
    % Keep only the 4.5 MHz LTE channel: removes the HackRF spur at -3.18 MHz, which
    % otherwise biases lteFrequencyOffset by several kHz.
    b = fir1(160, 2.4e6 / (fs/2));
    x = filter(b, 1, x);
    x = x(81:end);                                         % undo the filter's 80-sample delay

    fprintf('\n===== %g s into the recording =====\n', t0);
    enb = struct('NDLRB', 25, 'DuplexMode', 'FDD', 'CyclicPrefix', 'Normal', 'CellRefP', 1, 'NSubframe', 0);
    cec = struct('PilotAverage', 'UserDefined', 'FreqWindow', 13, 'TimeWindow', 9, ...
                 'InterpType', 'cubic', 'InterpWindow', 'Centered', 'InterpWinSize', 1);
    % Frequency offset: lteFrequencyOffset's estimate first; if the MIB fails with it, try
    % every offset from -7.5 to +7.5 kHz and keep the first one whose MIB passes its CRC.
    % (No input from the Python decoder: the MIB CRC alone decides.)
    x0 = x; base = enb;
    cands = [lteFrequencyOffset(enb, x0), -7500:500:7500];
    ok = false;
    for fo = cands
        enb = base;
        x = lteFrequencyCorrect(enb, x0, fo);
        [cid, off] = lteCellSearch(enb, x);
        enb.NCellID = cid;
        x = x(1+off:end);
        grid = lteOFDMDemodulate(enb, x);
        enb.CellRefP = 4;                                  % unknown yet: estimate for 4 ports
        sf0 = grid(:, 1:14);
        [hest, nest] = lteDLChannelEstimate(enb, cec, sf0);
        [pbchRx, pbchHest] = lteExtractResources(ltePBCHIndices(enb), sf0, hest);
        [~, ~, nfmod4, mib, enb.CellRefP] = ltePBCHDecode(enb, pbchRx, pbchHest, nest);
        if enb.CellRefP > 0, ok = true; break; end
    end
    if ~ok
        fprintf('ltePBCHDecode       MIB NOT decoded at any offset\n'); continue
    end
    how = 'lteFrequencyOffset estimate';
    if fo ~= cands(1), how = 'offset search, MIB CRC passed'; end
    fprintf('lteCellSearch       PCI %d, frequency offset %+.2f kHz (%s), timing offset %d samples\n', ...
            cid, fo/1e3, how, off);
    enb = lteMIB(mib, enb);
    enb.NFrame = enb.NFrame + nfmod4;
    fprintf('ltePBCHDecode       MIB OK: NDLRB %d, CellRefP %d, PHICH %s / Ng %s, SFN %d\n', ...
            enb.NDLRB, enb.CellRefP, enb.PHICHDuration, enb.Ng, enb.NFrame);

    % --- SIB1: subframe 5 of even frames
    nsf = floor(size(grid, 2) / 14);
    found = false;
    for f = 0:floor(nsf/10)
        sfi = f*10 + 5;
        if sfi >= nsf, break; end
        e = enb; e.NFrame = mod(enb.NFrame + f, 1024); e.NSubframe = 5;
        if mod(e.NFrame, 2) ~= 0, continue; end
        sg = grid(:, sfi*14 + (1:14));
        [hest, nest] = lteDLChannelEstimate(e, cec, sg);
        [rx, h] = lteExtractResources(ltePCFICHIndices(e), sg, hest);
        e.CFI = lteCFIDecode(ltePCFICHDecode(e, rx, h, nest));
        [rx, h] = lteExtractResources(ltePDCCHIndices(e), sg, hest);
        dciBits = ltePDCCHDecode(e, rx, h, nest);
        pdcch = struct('RNTI', 65535, 'ControlChannelType', 'PDCCH', 'EnableCarrierIndication', 'Off', ...
                       'SearchSpace', 'Common', 'EnableSRSRequest', 'Off', 'EnableMultipleCSIRequest', 'Off', ...
                       'NTxAnts', 1);
        dcis = ltePDCCHSearch(e, pdcch, dciBits);
        for k = 1:numel(dcis)
            d = dcis{k};
            if ~strcmp(d.DCIFormat, 'Format1A'), continue; end
            pdsch = struct('RNTI', 65535, 'TxScheme', 'Port0', 'Modulation', {{'QPSK'}}, 'NLayers', 1, 'RV', d.RV);
            if e.CellRefP > 1, pdsch.TxScheme = 'TxDiversity'; pdsch.NLayers = e.CellRefP; end
            pdsch.PRBSet = lteDCIResourceAllocation(e, d);
            n1a = 2 + mod(d.TPCPUCCH, 2);                  % 36.213: N_PRB^1A = 3 if TPC LSB = 1, else 2
            trblklen = lteTBS(n1a, d.ModCoding);
            [rx, h] = lteExtractResources(ltePDSCHIndices(e, pdsch, pdsch.PRBSet), sg, hest);
            cws = ltePDSCHDecode(e, pdsch, rx, h, nest);
            [sib1, crc] = lteDLSCHDecode(e, pdsch, trblklen, cws);
            if iscell(sib1), sib1 = sib1{1}; end
            crc = crc(1);
            hexs = sprintf('%02x', bin2dec(reshape(char('0' + sib1(1:floor(end/8)*8)), 8, [])'));
            res = 'FAIL'; if crc == 0, res = 'PASS'; end
            fprintf('SIB1 (SFN %d)       DCI 1A, PRBs %d-%d, MCS %d, RV %d, TBS %d, CRC %s\n', e.NFrame, ...
                    min(pdsch.PRBSet), max(pdsch.PRBSet), d.ModCoding, d.RV, trblklen, res);
            fprintf('SIB1 bytes          %s\n', hexs);
            found = found || crc == 0;
        end
    end
    if ~found, fprintf('SIB1                not decoded in this slice\n'); end
end
end
