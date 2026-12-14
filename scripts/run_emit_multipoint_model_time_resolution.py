#!/usr/bin/env python3
"""Offline P0 time-resolution diagnostic; refine both tracking and emission.

Pass --time-refinement 2 or 4 in addition to the original model adapter's
upstream arguments. Only a verified private staged deck is changed. The P0
source checks, engine, original particles and physical emission time are kept.
This does not certify convergence or change a production machine workflow.
"""
import argparse
from decimal import Decimal
from functools import wraps
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_emit_multipoint_model as adapter
from scripts.run_emit_multipoint_model_stage_progress import install_policy as install_progress_policy


MANUAL='https://portal.nersc.gov/project/m669/IMPACT-T/documents/ImpactTv2.pdf'


def refine_deck(text,factor):
    if type(factor) is not int or factor not in (2,4):
        raise ValueError('Choose a time refinement factor of 2 or 4')
    lines=text.splitlines(keepends=True)
    if len(lines)<10:
        raise ValueError('Expected the verified P0 deck')
    header=lines[1].split();emission=lines[4].split()
    if (len(header)!=3 or Decimal(header[0])!=Decimal('1e-12')
            or header[1:]!=['42000','1'] or len(emission)!=5
            or emission[:4]!=['16','0','0','1200'] or Decimal(emission[4])!=Decimal('1.2e-9')):
        raise ValueError('Only the original P0 tracking/emission settings may be refined')
    if any(len(row.split())>3 and row.split()[3]=='-4' for row in lines[9:]):
        raise ValueError('Local time-step change cards are not supported by this diagnostic')

    def replace_tokens(line,changes):
        tokens=list(re.finditer(r'\S+',line))
        for index,value in sorted(changes.items(),reverse=True):
            start,end=tokens[index].span()
            line=line[:start]+str(value)+line[end:]
        return line

    old_dt=Decimal(header[0]);new_dt=old_dt/factor
    old_steps=int(header[1]);new_steps=old_steps*factor
    old_emission=int(emission[3]);new_emission=old_emission*factor
    lines[1]=replace_tokens(lines[1],{0:format(new_dt,'E'),1:new_steps})
    lines[4]=replace_tokens(lines[4],{3:new_emission})
    assert old_dt*old_steps==new_dt*new_steps
    settings=dict(factor=factor,source_time_step_s=float(old_dt),time_step_s=float(new_dt),
        source_max_steps=old_steps,max_steps=new_steps,maximum_tracking_time_s=float(new_dt*new_steps),
        source_emission_steps=old_emission,emission_steps=new_emission,
        emission_time_s=float(Decimal(emission[4])),emission_time_step_s=float(Decimal(emission[4])/new_emission),
        scope='Offline time-resolution sensitivity; all other deck tokens preserved',manual=MANUAL)
    return ''.join(lines),settings


def install_policy(module,factor):
    if type(factor) is not int or factor not in (2,4):
        raise ValueError('Choose a time refinement factor of 2 or 4')
    original_import,original_save=module.import_model,module.save
    policy=dict(kind='p0_time_refinement_v1',factor=factor,wrapper_path=str(Path(__file__).resolve()),
                wrapper_sha256=module.digest(__file__),usage='algorithm_test_only',manual=MANUAL)

    @wraps(original_import)
    def import_model(repository):
        root,impact=original_import(repository)
        previous=getattr(impact.prepare_macroparticles,'_time_refinement_factor',None)
        if previous is not None:
            if previous!=factor:
                raise ValueError('Cannot change an already installed refinement policy')
            return root,impact
        original_prepare=impact.prepare_macroparticles

        @wraps(original_prepare)
        def prepare_macroparticles(directory,requested):
            settings=original_prepare(directory,requested)
            deck=Path(directory)/'ImpactT.in'
            old_hash=module.digest(deck)
            refined,numerical=refine_deck(deck.read_text(),factor)
            deck.write_text(refined)
            module.save(Path(directory).parent/'time_resolution.json',dict(policy=policy,settings=numerical,
                source_deck_sha256=old_hash,refined_deck_sha256=module.digest(deck)))
            return dict(settings,time_resolution=numerical)

        prepare_macroparticles._time_refinement_factor=factor
        impact.prepare_macroparticles=prepare_macroparticles
        return root,impact

    @wraps(original_save)
    def save(path,value):
        if Path(path).name=='algorithm_test.json' and value.get('command')=='upstream':
            value=dict(value,numerical_policy=dict(policy))
        return original_save(path,value)

    module.import_model,module.save=import_model,save


def main():
    parser=argparse.ArgumentParser(add_help=False,description=__doc__)
    parser.add_argument('--time-refinement',type=int,choices=(2,4),required=True)
    args,remaining=parser.parse_known_args()
    if 'upstream' not in remaining or 'downstream' in remaining:
        parser.error('Time refinement is an upstream-only offline diagnostic')
    install_progress_policy(adapter)
    install_policy(adapter,args.time_refinement)
    sys.argv=[sys.argv[0],*remaining]
    adapter.main()


if __name__=='__main__':
    main()
