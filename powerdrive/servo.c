// Training only. Mirrors workbench.power and the live ramp. No privileged inputs
// to the control policy. All trace channels are post-step learning diagnostics.
#include <mujoco/mujoco.h>
#include <math.h>
void servo(const mjModel *m, mjData *d, double *target, const double *increments,
           const double *cfg, const int *ids, double *switches, double *trace) {
    double stall=cfg[0],speed=cfg[1],kp=cfg[2],kd=cfg[3],loss=cfg[4],room=cfg[5];
    for (int j=0;j<20;j++) {
        double work[5]={0}, torque[15], mechanical=0, copper=0;
        double *r=trace+36*j;
        for(int i=0;i<15;i++) {
            const double *range=m->jnt_range+2*(1+i);
            target[i]=mju_clip(target[i]+increments[15*j+i],range[0],range[1]);
            double v=d->qvel[6+i];
            double request=kp*(target[i]-d->qpos[7+i])-kd*v;
            double limit=stall*(1-mju_clip((request<0?-v:v)/speed,0,1));
            torque[i]=mju_clip(request,-limit,limit);
            mechanical+=fmax(torque[i]*v,0)/.8;
            copper+=loss*((torque[i]/stall)*(torque[i]/stall));
        }
        double scale=mechanical+copper>room ? 2*room/(mechanical+sqrt(mechanical*mechanical+4*room*copper)):1;
        for(int i=0;i<15;i++) {
            double t=d->ctrl[i]=torque[i]*scale*cfg[6+i];
            work[i/3]+=.001*t*d->qvel[6+i];
            r[0]+=.2+fmax(t*d->qvel[6+i],0)/.8+loss*((t/stall)*(t/stall));
        }
        mj_step(m,d);
        const double *R=d->xmat+9;
        for(int a=0;a<2;a++) {
            r[2+a]=R[a]*d->qvel[0]+R[a+3]*d->qvel[1];
            r[10+a]=d->xpos[3+a];
            r[12+a]=d->qvel[a];
        }
        r[4]=d->qvel[5]; r[5]=d->subtree_com[5]; r[6]=1;
        r[7]=10; r[8]=-10; r[9]=fabs(R[8]);
        r[14]=d->qvel[2]; r[15]=hypot(d->qvel[3],d->qvel[4]);
        r[16]=10; r[17]=-10;
        for(int k=0;k<16;k++) {
            const int g=ids[10+k];
            const double *p=d->geom_xpos+3*g;
            const double *size=m->geom_size+3*g;
            for(int axis=0;axis<=2;axis+=2) {
                double h=size[0]+fabs(d->geom_xmat[9*g+axis*3+2])*size[1];
                int n=axis?7:16;
                r[n]=fmin(r[n],p[axis]-h);
                r[n+1]=fmax(r[n+1],p[axis]+h);
            }
        }
        for(int i=0;i<d->ncon;i++) {
            const mjContact *c=&d->contact[i];
            double f[6];
            mj_contactForce(m,d,i,f);
            if(f[0]<=1e-8) continue;
            if(!c->geom[0]||!c->geom[1]) r[6]=0;
            r[1]=fmax(r[1],-c->dist);
            if((c->geom[0]==ids[9]&&c->geom[1]<=4)||(c->geom[1]==ids[9]&&c->geom[0]<=4)) r[18]=1;
            for(int k=0;k<5;k++) {
                int tip=ids[k];
                if(c->geom[0]!=tip && c->geom[1]!=tip) continue;
                switches[k]=1;
                int surface=c->geom[0]==tip?c->geom[1]:c->geom[0];
                if(!surface) r[19+k]+=f[0];
                for(int w=0;w<4;w++) if(ids[5+w]==surface) {
                    r[24+w]+=f[0];
                    r[28+w]+=work[k];
                    r[32+w]=(w<2?-1:1)*d->qvel[w%2];
                }
            }
        }
    }
}
