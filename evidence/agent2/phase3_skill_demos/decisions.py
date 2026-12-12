"""Hand review of unmodified 64x64 frames, keyed by native pre-action step.
Never use success to infer visibility. Recheck geometry and real effects separately.
"""
# (target UUID prefix, visible single-frame choices). Other turns stay in the record only.
VISUAL={
 720102:{'bb1':[649,650,651], 'd23':[654,655,656,657,658,659,660,661,662,663,664,673,674,675,676]},
 720104:{'7f8':[960,961,963],'0f9':[964]},
 720105:{'a5b':[745,750,751,752,761,764,765,770,771,772,773,778,779,780,781]},
 720107:{'b5c':[904,905,911],'232':[906,907],'db5':[919,920]},
 720108:{'051':[869,870,871,872,873,875]},
 720109:{'492':[1035,1036,1037,1038,1039,1040,1041,1042,1055]},
 720117:{'abc':[808,809],'536':[810,814]},
 720121:{'559':[1060,1061,1062,1063],'786':[1064]},
 96241713:{'6c41':[105,106,107,108,111,112,117,118,121], 'd734':[141,142,143,144,145,146,147,148,149,150]},
 96241707:{'b314':[150,153,154,155,156,157,160,161,162,174,175,176,178,179,181]},
}
HISTORY={(96241707,182):'red death animation overlaps beef; use last strike and approach history',
         (720104,977):'drop below field of view upon pickup',
         (720108,879):'inventory gain during turn after passing the drop'}
# Include only the first effective recipe, not repeated actions from the same state.
RECIPES={'craft_table':('make_table','crafting_table'),'craft_planks':('process_materials','planks'),
         'craft_stick':('process_materials','stick'),'craft_sword':('make_tools','wooden_sword'),
         'craft_pickaxe':('make_tools','wooden_pickaxe'),'place_table':('place_table','crafting_table'),
         'craft_torch':('make_supplies','torch'),'place_torch':('make_supplies','torch')}
# Manual inspection required for visual block choices. Never treat arbitrary chop as coal.
BLOCKS={(96241706,75):'log',(96241713,7):'log',(96241716,191):'coal_ore',(96241723,367):'coal_ore'}
