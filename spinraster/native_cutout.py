"""Retain the selected raw receiver rectangle with its original phase encoding."""

from dataclasses import dataclass

import numpy as np

from .native import npy_bytes, package, stable_json
from .values import integer


@dataclass(frozen=True)
class NativeWindow:
    report: dict
    arrays: dict

    def archive_bytes(self):
        files={f'original/{key}.npy':npy_bytes(value) for key,value in self.arrays.items()}
        return package({'selection.json':stable_json(self.report),**files})


def inspect_window(capture,settings):
    height,width=capture.shape
    centre_r=integer(settings.get('center_row',height//2),'Phase encode row',0,height-1)
    centre_c=integer(settings.get('center_channel',width//2),'Readout sample',0,width-1)
    half_r=integer(settings.get('half_rows',8),'Half width in phase rows',0,80)
    half_c=integer(settings.get('half_channels',8),'Half width in readout samples',0,80)
    echo=integer(settings.get('echo',0),'Acquired echo index',0,capture.echoes-1)
    coil=integer(settings.get('coil',0),'Receiver coil index',0,capture.coils-1)
    ys=slice(max(0,centre_r-half_r),min(height,centre_r+half_r+1))
    xs=slice(max(0,centre_c-half_c),min(width,centre_c+half_c+1))
    support=capture.arrays['receive_support'][echo,coil,ys,xs]
    fields={'receive':capture.arrays['receive'][echo,coil,ys,xs],
            'receive_support':support,'phase_cycles_per_mm':capture.ky[ys],
            'read_cycles_per_mm':capture.kx[xs],'shot_seconds':capture.arrays['shot_seconds'][echo,ys]}
    if 'readout_direction' in capture.arrays:
        raw_direction=capture.arrays['readout_direction'][ys]
        normal=capture.kx[xs]
        reversed_value=capture.kx[::-1][xs]
        fields['raw_readout_direction']=raw_direction
        fields['row_physical_read_cycles_per_mm']=np.where(raw_direction[:,None]>0,normal,reversed_value)
    report={'schema':'spinraster-cartesian-cutout/1','capture_sha256':capture.sha256,
            'echo_index':echo,'echo_seconds':float(capture.arrays['echo_seconds'][echo]),
            'receiver_coil':capture.coil_labels[coil],'original_columns':[xs.start,xs.stop],
            'original_rows':[ys.start,ys.stop],'original_support_count':int(support.sum()),
            'unsupported_original_count':int(support.size-support.sum()),
            'values_remain_as_recorded_without_axis_reversal':True}
    cutout=NativeWindow(report,fields)
    return cutout,report
